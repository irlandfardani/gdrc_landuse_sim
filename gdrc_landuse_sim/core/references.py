"""Pustaka metode dan data (APA 7). Laporan hanya memuat rujukan yang metodenya dipakai."""
from __future__ import annotations

from typing import Iterable

REFS = {
    "muller1994": ("Muller & Middleton, 1994", "Muller, M. R., & Middleton, J. (1994). A Markov model of land-use change dynamics in the Niagara Region, Ontario, Canada. *Landscape Ecology, 9*(2), 151-157."),
    "takada2010": ("Takada et al., 2010", "Takada, T., Miyamoto, A., & Hasegawa, S. F. (2010). Derivation of a yearly transition probability matrix for land-use dynamics and its applications. *Landscape Ecology, 25*(4), 561-572. https://doi.org/10.1007/s10980-009-9433-x"),
    "white1993": ("White & Engelen, 1993", "White, R., & Engelen, G. (1993). Cellular automata and fractal urban form: A cellular modelling approach to the evolution of urban land-use patterns. *Environment and Planning A, 25*(8), 1175-1199."),
    "eastman1995": ("Eastman et al., 1995", "Eastman, J. R., Jin, W., Kyem, P. A. K., & Toledano, J. (1995). Raster procedures for multi-criteria/multi-objective decisions. *Photogrammetric Engineering & Remote Sensing, 61*(5), 539-547."),
    "eastman2009": ("Eastman, 2009", "Eastman, J. R. (2009). *IDRISI Taiga guide to GIS and image processing*. Clark Labs, Clark University."),
    "saaty1980": ("Saaty, 1980", "Saaty, T. L. (1980). *The analytic hierarchy process*. McGraw-Hill."),
    "deming1940": ("Deming & Stephan, 1940", "Deming, W. E., & Stephan, F. F. (1940). On a least squares adjustment of a sampled frequency table when the expected marginal totals are known. *The Annals of Mathematical Statistics, 11*(4), 427-444."),
    "liu2017": ("Liu et al., 2017", "Liu, X., Liang, X., Li, X., Xu, X., Ou, J., Chen, Y., Li, S., Wang, S., & Pei, F. (2017). A future land use simulation model (FLUS) for simulating multiple land use scenarios by coupling human and natural effects. *Landscape and Urban Planning, 168*, 94-116."),
    "liang2021": ("Liang et al., 2021", "Liang, X., Guan, Q., Clarke, K. C., Liu, S., Wang, B., & Yao, Y. (2021). Understanding the drivers of sustainable land expansion using a patch-generating land use simulation (PLUS) model: A case study in Wuhan, China. *Computers, Environment and Urban Systems, 85*, 101569."),
    "breiman2001": ("Breiman, 2001", "Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32."),
    "rumelhart1986": ("Rumelhart et al., 1986", "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature, 323*, 533-536."),
    "chen2016": ("Chen & Guestrin, 2016", "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785-794)."),
    "friedman2001": ("Friedman, 2001", "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189-1232."),
    "mcfadden1974": ("McFadden, 1974", "McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In P. Zarembka (Ed.), *Frontiers in econometrics* (pp. 105-142). Academic Press."),
    "roberts2017": ("Roberts et al., 2017", "Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913-929."),
    "pontius2000": ("Pontius, 2000", "Pontius, R. G., Jr. (2000). Quantification error versus location error in comparison of categorical maps. *Photogrammetric Engineering & Remote Sensing, 66*(8), 1011-1016."),
    "pontius2008": ("Pontius et al., 2008", "Pontius, R. G., Jr., Boersma, W., Castella, J.-C., Clarke, K., de Nijs, T., Dietzel, C., et al. (2008). Comparing the input, output, and validation maps for several models of land change. *The Annals of Regional Science, 42*(1), 11-37."),
    "pontius2011": ("Pontius & Millones, 2011", "Pontius, R. G., Jr., & Millones, M. (2011). Death to Kappa: Birth of quantity disagreement and allocation disagreement for accuracy assessment. *International Journal of Remote Sensing, 32*(15), 4407-4429."),
    "hagen2003": ("Hagen, 2003", "Hagen, A. (2003). Fuzzy set approach to assessing similarity of categorical maps. *International Journal of Geographical Information Science, 17*(3), 235-249. https://doi.org/10.1080/13658810210157822"),
    "fawcett2006": ("Fawcett, 2006", "Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861-874."),
    "bergsma2013": ("Bergsma, 2013", "Bergsma, W. (2013). A bias-correction for Cramér's V and Tschuprow's T. *Journal of the Korean Statistical Society, 42*(3), 323-328. https://doi.org/10.1016/j.jkss.2012.10.002"),
    "mcgarigal1995": ("McGarigal & Marks, 1995", "McGarigal, K., & Marks, B. J. (1995). *FRAGSTATS: Spatial pattern analysis program for quantifying landscape structure* (General Technical Report PNW-GTR-351). USDA Forest Service."),
    # data
    "karra2021": ("Karra et al., 2021", "Karra, K., Kontgis, C., Statman-Weil, Z., Mazzariello, J. C., Mathis, M., & Brumby, S. P. (2021). Global land use/land cover with Sentinel 2 and deep learning. In *2021 IEEE International Geoscience and Remote Sensing Symposium IGARSS* (pp. 4704-4707)."),
    "brown2022": ("Brown et al., 2022", "Brown, C. F., Brumby, S. P., Guzder-Williams, B., Birch, T., Hyde, S. B., Mazzariello, J., et al. (2022). Dynamic World, near real-time global 10 m land use land cover mapping. *Scientific Data, 9*, 251."),
    "zanaga2021": ("Zanaga et al., 2021", "Zanaga, D., Van De Kerchove, R., De Keersmaecker, W., Souverijns, N., Brockmann, C., Quast, R., et al. (2021). *ESA WorldCover 10 m 2020 v100* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.5571936"),
    "elvidge2021": ("Elvidge et al., 2021", "Elvidge, C. D., Zhizhin, M., Ghosh, T., Hsu, F.-C., & Taneja, J. (2021). Annual time series of global VIIRS nighttime lights derived from monthly averages: 2012 to 2019. *Remote Sensing, 13*(5), 922. https://doi.org/10.3390/rs13050922"),
    "pekel2016": ("Pekel et al., 2016", "Pekel, J.-F., Cottam, A., Gorelick, N., & Belward, A. S. (2016). High-resolution mapping of global surface water and its long-term changes. *Nature, 540*, 418-422."),
    "worldpop2025": ("Bondarenko et al., 2025", "Bondarenko, M., Priyatikanto, R., et al. (2025). *Constrained estimates of 2015-2030 total number of people per grid square, R2025A version v1* [Data set]. WorldPop, University of Southampton. https://doi.org/10.5258/SOTON/WP00839"),
    "osm": ("OpenStreetMap contributors", "OpenStreetMap contributors. *OpenStreetMap* [Data set]. https://www.openstreetmap.org/copyright"),
    "copdem": ("Copernicus DEM GLO-30", "European Space Agency. *Copernicus DEM GLO-30* [Data set]."),
}

DATA_HINTS = [("esri", "karra2021"), ("karra", "karra2021"), ("dynamic world", "brown2022"), ("dynamicworld", "brown2022"), ("worldcover", "zanaga2021"),
              ("zanaga", "zanaga2021"), ("viirs", "elvidge2021"), ("elvidge", "elvidge2021"), ("jrc", "pekel2016"), ("pekel", "pekel2016"),
              ("worldpop", "worldpop2025"), ("osm_", "osm"), ("openstreetmap", "osm"), ("copernicus dem", "copdem")]


def data_refs(texts: Iterable[str]) -> list[str]:
    out = []
    for t in texts:
        low = (t or "").lower()
        out += [r for h, r in DATA_HINTS if h in low]
    return list(dict.fromkeys(out))


class Citer:
    """Mencatat rujukan yang benar-benar disitir di laporan."""

    def __init__(self) -> None:
        self.used: list[str] = []

    def __call__(self, *keys: str) -> str:
        for k in keys:
            if k not in self.used:
                self.used.append(k)
        return "(" + "; ".join(REFS[k][0] for k in keys) + ")"

    def bibliography(self) -> list[str]:
        return sorted((REFS[k][1] for k in self.used), key=lambda s: s.replace("*", "").lower())
