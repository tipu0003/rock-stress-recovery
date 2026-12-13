# Public data sources and attribution

This record credits the original creators of the input data. Each source retains its own terms. The derived stress fields are numerical responses of an idealized elastic model. No stress values from these calculations represent direct measurements of stress in the source specimens.

## Calibration specimens

Jess McBeck (2020), *The mixology of precursory strain partitioning approaching brittle failure in rocks*, NIRD Research Data Archive. [10.11582/2020.00002](https://doi.org/10.11582/2020.00002). The [original record](https://archive.sigma2.no/dataset/52AF2CF9-8347-4FAF-8488-B441AC5A011E) specifies [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The analysis uses digital volume correlation data from twelve specimens. The companion article is [McBeck et al. (2020)](https://doi.org/10.1093/gji/ggaa121).

## Clashach sandstone

Contains data supplied by permission of the Natural Environment Research Council 2022.

Cartwright-Taylor, A., Butler, I.B., Fusseis, F., Ling, M., Andò, E., Mangriotis, M.D., Main, I.G., Rizzo, R.E., Marti, S., Leung, D.D. and Magdysyuk, O.V. (2022), *Micromechanics of shear failure in a porous rock: a combined dataset of high-resolution time-resolved 3D x-ray micro-tomography volumes and local 3D strain fields with contemporaneous acoustic emissions and ultrasonic velocity survey waveforms*, NERC EDS National Geoscience Data Centre. [10.5285/56c7802c-93db-4f0f-8b89-e18e10215633](https://doi.org/10.5285/56c7802c-93db-4f0f-8b89-e18e10215633). The [BGS record](https://www2.bgs.ac.uk/nationalgeosciencedatacentre/citedData/catalogue/56c7802c-93db-4f0f-8b89-e18e10215633.html) specifies the [Open Government Licence v2.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/2/). The study uses the incremental volumetric strain images of CL04 and CL10. The companion article is [Cartwright-Taylor et al. (2022)](https://doi.org/10.1038/s41467-022-33855-z).

## Saint-Maximin limestone

Catherine Doré-Ossipyan and Adriana Quacquarelli (2025) deposited the local strain and porosity datasets in Zenodo under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The specimen codes below link the numerical inputs with the archive names. The companion article is [Doré-Ossipyan et al. (2025)](https://doi.org/10.1029/2025JB031620).

The evaluation covers four specimens. SML11, SML13, SML16a and SML47a correspond to [SML8011](https://doi.org/10.5281/zenodo.15130766), [SML8013](https://doi.org/10.5281/zenodo.15130923), [SML8016a](https://doi.org/10.5281/zenodo.15130963) and [SML8047a](https://doi.org/10.5281/zenodo.15130873), respectively.

## Modifications and indexing

The archive contains processed arrays from these sources. It excludes raw tomograms and publication files. The inputs use the scalar strain channel for calibration, incremental volumetric strain for Clashach and the negative trace of the local strain tensor for Saint-Maximin. Preparation omitted the first two MONZ04 frames, the last empty CL04 frame and each limestone reference state.

The central 28 × 24 × 24 window in vertical, transverse and horizontal order was pooled in blocks of eight. A block contributed its mean if at least four samples were finite. The mask retained cells whose transverse centres lay within radius six. Each field was scaled by the 95th percentile of the absolute finite values and clipped to [−2, 2]. The ratio of Gaussian-filtered valid values to Gaussian-filtered validity weights supplied missing cells, with a width of 0.9 cell and a denominator floor of 1e−10. The active-cell mean was then removed. Observation indices start at zero for the retained series in each specimen.

The first 32 fields in observation-index and specimen-ID order comprise the calibration array. The evaluation array contains the full 125 retained fields in six other specimens. Each transformed load prescribes eigenstrain in a homogeneous solid. The coarse and refined stresses and the frozen CNN predictions are computational products derived from these inputs. Please preserve source attribution and the applicable licence notices when redistributing the data.
