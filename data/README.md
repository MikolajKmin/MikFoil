# Data

`airfoil_data/` has airfoil coordinates in the Selig and Lednicer formats.

`validation_data/` has measurements and results of other codes:

- `ASPIRE/`: measured pressure on six NACA airfoils from the [ASPIRE](https://github.com/hwlee924/Large-Airfoil-Model/tree/main/ASPIRE/Airfoils) database. `create_validation_cases` reads the conditions from the file names. The source of every dataset is in its `tags.json`. Four files of NACA 4412 are left out, because they don't hold the measurement in their name:
  - TR-563, Re 3.1e6: 12° was a copy of 8°, and -2° was almost a copy of 0°.
  - TR-613, Re 1.8e6: 12° was a copy of 8°.
  - TR-613, Re 2.4e5: 24° was a saved web page without data.
- `NASA_TMR/`: files from the NASA [Turbulence Modeling Resource](https://tmbwg.github.io/turbmodels/).
  - `NACA0012_Gregory_alpha10_Re2.88e6.csv`: pressure on the upper surface, Gregory and O'Reilly, R&M 3726, 1970 ([file](https://tmbwg.github.io/turbmodels/NACA0012_validation/CP_Gregory_expdata.dat)).
  - `NACA4412_ColesWadcock_alpha13.87_Re1.52e6.csv`: pressure, Coles and Wadcock, AIAA Journal 17(4), 1979 ([file](https://tmbwg.github.io/turbmodels/NACA4412sep_validation/naca4412.cp.expt.dat)).
  - `n0012clcd_cfl3d_sstv.dat`, `n4412_cfl3d_cp_sst.dat`: results of the CFL3D code on a mesh of 897 x 257 points.
- `UIUC/`: lift and drag of SD7003, Selig et al., 1995.
