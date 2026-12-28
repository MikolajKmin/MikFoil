# Data

`airfoil_data/` has airfoil coordinates in the Selig and Lednicer formats.

`validation_data/` has measurements and results of other codes:

- `ASPIRE/`: measured pressure on six NACA airfoils from the [ASPIRE](https://github.com/hwlee924/Large-Airfoil-Model/tree/main/ASPIRE/Airfoils) database. `create_validation_cases` reads the conditions from the file names. The source of every dataset is in its `tags.json`. Four mislabelled files of NACA 4412 are left out.
- `NASA_TMR/`: files from the NASA [Turbulence Modeling Resource](https://tmbwg.github.io/turbmodels/).
  - `NACA0012_Gregory_alpha10_Re2.88e6.csv`: pressure on the upper surface, Gregory and O'Reilly, R&M 3726, 1970 ([file](https://tmbwg.github.io/turbmodels/NACA0012_validation/CP_Gregory_expdata.dat)).
  - `NACA4412_ColesWadcock_alpha13.87_Re1.52e6.csv`: pressure, Coles and Wadcock, AIAA Journal 17(4), 1979 ([file](https://tmbwg.github.io/turbmodels/NACA4412sep_validation/naca4412.cp.expt.dat)).
  - `n0012clcd_cfl3d_sstv.dat`, `n4412_cfl3d_cp_sst.dat`: results of the CFL3D code on a mesh of 897 x 257 points.

The MIT license covers the code of MikFoil, not the data in this folder, which belongs to its sources. If you use the measurements, cite the original reports and the ASPIRE paper (Lee et al., [Large Airfoil Models](https://arxiv.org/abs/2410.08392), 2024).
