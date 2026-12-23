/***********************************************************************
/
/  GRID CLASS (SET THE MHD-CT MAGNETIC FIELD FROM A VECTOR POTENTIAL)
/
/  PURPOSE:  Read an edge-centered vector potential A from HDF5 files and
/            set the face-centered field to B = Curl(A) + UniformB.
/
/            A[dim] is read into ElectricField[dim], which has exactly the
/            edge centering of the CT scheme (Ex at (i, j-1/2, k-1/2), etc.),
/            and the faces come from MHD_Curl, the same discrete curl the CT
/            update applies to E.  The discrete divergence of a discrete curl
/            vanishes identically, so div(B) = 0 to round-off in every cell,
/            including on processor-tile boundaries (neighbouring tiles build
/            their shared faces from the same edge values of A).
/
/            File layout for A[dim] (as written by pc2enzo.py): one HDF5
/            dataset named like the file, shape (1, Nz+1, Ny+1, Nx+1) with the
/            +1 dropped along dim itself; the upper layer is the periodic copy
/            of the first.  Offset is the tile's cell offset in the file
/            (ParallelRootGridIO), as for the cell-centered fields.
/
/            Scale multiplies A after reading, for unit conversion.  The
/            uniform field UniformB (code units) is added to the faces.
/            ElectricField is left zeroed and the cell-centered field is set
/            from the faces.
/
/  RETURNS:  SUCCESS or FAIL
/
************************************************************************/

#include <hdf5.h>
#include <stdio.h>
#include "ErrorExceptions.h"
#include "macros_and_parameters.h"
#include "typedefs.h"
#include "global_data.h"
#include "Fluxes.h"
#include "GridList.h"
#include "ExternalBoundary.h"
#include "Grid.h"

int ReadFile(char *name, int Rank, int Dim[], int StartIndex[],
             int EndIndex[], int BufferOffset[], float *buffer,
             inits_type **tempbuffer, int Part, int Npart);

int grid::MHDCTInitializeFromVectorPotential(char *VectorPotentialNames[],
                                             int Offset[], float Scale,
                                             float UniformB[])
{
  if (ProcessorNumber != MyProcessorNumber)
    return SUCCESS;

  if (!UseMHDCT)
    ENZO_FAIL("MHDCTInitializeFromVectorPotential requires MHD-CT.\n");

  inits_type *tempbuffer = NULL;
  int dim, idim, i, j, k;

  for (dim = 0; dim < 3; dim++) {
    for (i = 0; i < ElectricSize[dim]; i++)
      ElectricField[dim][i] = 0.0;
    if (VectorPotentialNames[dim] == NULL)
      continue;

    /* For GridRank < 3 the unused directions have a single edge. */
    int eStart[3], eEnd[3];
    for (idim = 0; idim < 3; idim++) {
      eStart[idim] = MHDeStartIndex[dim][idim];
      eEnd[idim]   = (idim < GridRank) ? MHDeEndIndex[dim][idim]
                                       : MHDeStartIndex[dim][idim];
    }
    if (ReadFile(VectorPotentialNames[dim], GridRank, ElectricDims[dim],
                 eStart, eEnd, Offset, ElectricField[dim], &tempbuffer,
                 0, 1) == FAIL) {
      ENZO_VFAIL("Error reading vector potential component %"ISYM".\n", dim)
    }

    int *eD = ElectricDims[dim];
    if (Scale != 1.0)
      for (i = 0; i < ElectricSize[dim]; i++)
        ElectricField[dim][i] *= Scale;

    /* Rank < 3: copy the single plane of edges along each unused
       direction to the second one, which MHD_Curl also touches. */
    for (k = 0; k < eD[2]; k++)
      for (j = 0; j < eD[1]; j++)
        for (i = 0; i < eD[0]; i++) {
          int si = (GridRank < 1) ? 0 : i;
          int sj = (GridRank < 2) ? eStart[1] : j;
          int sk = (GridRank < 3) ? eStart[2] : k;
          if (si == i && sj == j && sk == k) continue;
          ElectricField[dim][i + eD[0]*(j + eD[1]*k)] =
            ElectricField[dim][si + eD[0]*(sj + eD[1]*sk)];
        }
  }

  if (this->MHD_Curl(GridStartIndex, GridEndIndex, 0) == FAIL)
    ENZO_FAIL("Error in MHD_Curl (vector potential).\n");

  for (dim = 0; dim < 3; dim++) {
    for (i = 0; i < MagneticSize[dim]; i++)
      MagneticField[dim][i] += UniformB[dim];
    /* ElectricField is a real field from here on; do not leave A in it. */
    for (i = 0; i < ElectricSize[dim]; i++)
      ElectricField[dim][i] = 0.0;
  }

  if (this->CenterMagneticField() == FAIL)
    ENZO_FAIL("Error in CenterMagneticField (vector potential).\n");

  return SUCCESS;
}
