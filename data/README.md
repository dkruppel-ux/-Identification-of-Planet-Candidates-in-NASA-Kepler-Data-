# Kepler catalog snapshot

The CSV is a snapshot of the NASA Exoplanet Archive cumulative Kepler Objects of Interest table. It was retrieved on 28 November 2026 with the [archive TAP service](https://exoplanetarchive.ipac.caltech.edu/TAP/sync).

    SELECT kepid, kepoi_name, koi_disposition, koi_depth, koi_duration, koi_model_snr
    FROM cumulative

The 9,564 catalog rows are stored in the order returned by the archive. Use the included snapshot for reproduction because the live catalog or its returned row order can change.

- DOI [10.26133/NEA4](https://doi.org/10.26133/NEA4)
- SHA-256 cdd4f011612205317ccebf479bd72b1036eaeec1e64132473ce8e04ce9b6e9e4
