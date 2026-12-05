import copy
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Union, List

import numpy
from csep.core.catalogs import CSEPCatalog
from csep.core.forecasts import GriddedForecast, CatalogForecast
from csep.core.regions import CartesianGrid2D
from csep.utils.time_utils import datetime_to_utc_epoch

from floatcsep.utils.helpers import str2timewindow

log = logging.getLogger("floatLogger")

LAST_BIN = ("closed", "open")


@dataclass(frozen=True, eq=False)
class TestingSpace:
    """
    The testing space of an experiment: spatial grid, magnitude bins, last-bin rule and depth
    range. It is built once from the region configuration and fitted onto every forecast and
    test catalog (see :func:`conform` and :meth:`filters`).

    Args:
        region: Spatial grid. None means no spatial filter.
        magnitudes: Lower edges of the magnitude bins.
        dm: Width of the last magnitude bin.
        last_bin: ``closed`` (default), the last bin is ``[m_max, m_max + dm)``, or ``open``,
            the last bin holds every magnitude above ``m_max``.
        depth_min: Minimum depth, None for no lower bound.
        depth_max: Maximum depth (exclusive), None for no upper bound.
        mc: Minimum magnitude of each cell (NaN: the testing minimum), or None. Read from
            ``region_config.mc_map``, a text file with ``lon lat m_min`` per cell origin.
        mask: Cells left out of the test (True), or None. Read from ``region_config.mask``, a
            text file with the ``lon lat`` origins of the cells to leave out.
    """

    region: Optional[CartesianGrid2D]
    magnitudes: numpy.ndarray
    dm: float
    last_bin: str = "closed"
    depth_min: Optional[float] = None
    depth_max: Optional[float] = None
    mc: Optional[numpy.ndarray] = None
    mask: Optional[numpy.ndarray] = None

    @classmethod
    def from_config(cls, cfg: dict) -> "TestingSpace":
        mags = numpy.asarray(cfg["magnitudes"], dtype=float)
        dm = cfg.get("mag_bin") or (numpy.diff(mags)[-1] if mags.size > 1 else None)
        last_bin = cfg.get("last_bin", "closed")
        if last_bin not in LAST_BIN:
            raise ValueError(f"last_bin must be one of {LAST_BIN}, not '{last_bin}'")
        if last_bin == "closed" and not dm:
            raise ValueError("A closed last magnitude bin needs mag_bin for a single bin")
        region = cfg.get("region")
        mc = mask = None
        if cfg.get("mc_map") or cfg.get("mask"):
            if not isinstance(region, CartesianGrid2D):
                raise ValueError("mc_map and mask need a gridded testing region")
            dh = region.dh / 2
        if cfg.get("mc_map"):
            data = numpy.atleast_2d(numpy.loadtxt(cfg["mc_map"], dtype=float))
            mc = numpy.full(region.num_nodes, numpy.nan)
            mc[region.get_index_of(data[:, 0] + dh, data[:, 1] + dh)] = data[:, 2]
        if cfg.get("mask"):
            data = numpy.atleast_2d(numpy.loadtxt(cfg["mask"], dtype=float))
            mask = numpy.zeros(region.num_nodes, dtype=bool)
            mask[region.get_index_of(data[:, 0] + dh, data[:, 1] + dh)] = True
        return cls(
            region=region,
            magnitudes=mags,
            dm=float(dm) if dm else None,
            last_bin=last_bin,
            depth_min=cfg.get("depth_min"),
            depth_max=cfg.get("depth_max"),
            mc=mc,
            mask=mask,
        )

    @property
    def per_cell(self) -> bool:
        return self.mc is not None or self.mask is not None

    def filter_cells(self, catalog: CSEPCatalog) -> CSEPCatalog:
        """
        Drops the events of a catalog that lie in masked cells or below the minimum magnitude
        of their cell. Events outside the region are dropped too.
        """
        if not self.per_cell or catalog.get_number_of_events() == 0:
            return catalog
        catalog = catalog.filter_spatial(self.region, in_place=False)
        if catalog.get_number_of_events() == 0:
            return catalog
        idx = self.region.get_index_of(catalog.get_longitudes(), catalog.get_latitudes())
        keep = numpy.ones(idx.size, dtype=bool)
        if self.mask is not None:
            keep &= ~self.mask[idx]
        if self.mc is not None:
            mc = self.mc[idx]
            keep &= numpy.isnan(mc) | (catalog.get_magnitudes() >= mc - 1e-9)
        catalog.catalog = catalog.catalog[keep]
        return catalog

    @property
    def mag_min(self) -> float:
        return float(self.magnitudes[0])

    @property
    def mag_max(self) -> Optional[float]:
        """Upper magnitude edge (exclusive), or None if the last bin is open."""
        if self.last_bin == "open":
            return None
        return float(numpy.round(self.magnitudes[-1] + self.dm, 10))

    def filters(self, start: datetime = None, end: datetime = None) -> List[str]:
        """
        pyCSEP filter strings of the testing space and a time window ``[start, end)``.
        """
        f = []
        if start is not None:
            f.append(f"origin_time >= {datetime_to_utc_epoch(start)}")
        if end is not None:
            f.append(f"origin_time < {datetime_to_utc_epoch(end)}")
        f.append(f"magnitude >= {self.mag_min}")
        if self.mag_max is not None:
            f.append(f"magnitude < {self.mag_max}")
        if self.depth_min is not None:
            f.append(f"depth >= {self.depth_min}")
        if self.depth_max is not None:
            f.append(f"depth < {self.depth_max}")
        return f


def conform(
    forecast: Union[GriddedForecast, CatalogForecast], space: TestingSpace, window: str
) -> Union[GriddedForecast, CatalogForecast]:
    """
    Fits a forecast to the testing space of an experiment.

    * Catalog forecast: its synthetic catalogs are filtered to the time window, magnitude
      range, depth range and region of the testing space, as the test catalog is.
    * Gridded forecast: its cells must be those of the testing region, and one of its
      magnitude bins must start at the testing minimum. Its bins below the testing range, and
      above it if the last bin is closed, are dropped. Its other bins must start at testing bin
      edges, so a forecast may have coarser bins than the experiment but not shifted ones. With
      an open last bin, bins above it are kept (they fall in the open last bin).
    * With a per-cell minimum magnitude (``mc``) or ``mask``, the rates of masked cells and of
      bins below the minimum of their cell are set to zero, and catalog forecasts drop those
      synthetic events, as the test catalog does.

    Args:
        forecast: The forecast as loaded.
        space: Testing space of the experiment.
        window: Time window string of the forecast.

    Returns:
        The gridded forecast or a trimmed copy of it, or a filtered copy of the catalog forecast
        (the one given is not changed).
    """
    start, end = str2timewindow(window)
    if isinstance(forecast, CatalogForecast):
        forecast = copy.copy(forecast)
        forecast.filters = space.filters(start, end)
        forecast.apply_filters = True
        if space.region is not None:
            forecast.region = space.region
            forecast.filter_spatial = True
        if space.per_cell:
            loader = forecast.loader

            def cells(catalogs):
                for c in catalogs:
                    yield space.filter_cells(c)

            forecast.catalogs = cells(forecast.catalogs)
            forecast.loader = lambda **kw: cells(loader(**kw))
        return forecast

    name = forecast.name
    if isinstance(space.region, CartesianGrid2D) and isinstance(forecast.region, CartesianGrid2D):
        a, b = forecast.region.origins(), space.region.origins()
        same = a.shape == b.shape and numpy.allclose(
            a[numpy.lexsort(a.T)], b[numpy.lexsort(b.T)], atol=1e-6
        )
        if not same:
            raise ValueError(
                f"Forecast {name} ({window}): its {a.shape[0]} cells differ from the"
                f" {b.shape[0]} cells of the testing region"
            )

    fm, em = numpy.asarray(forecast.magnitudes, dtype=float), space.magnitudes
    tol = 1e-6 * max(space.dm or 1.0, 1.0)
    i0 = numpy.flatnonzero(numpy.abs(fm - em[0]) < tol)
    if i0.size == 0:
        raise ValueError(
            f"Forecast {name} ({window}): no magnitude bin starts at the testing minimum"
            f" {em[0]} (forecast bins [{fm.min()}, ..., {fm.max()}])"
        )
    i0 = i0[0]
    i1 = fm.size
    if space.mag_max is not None:
        i1 = i0 + int(numpy.sum(fm[i0:] < space.mag_max - tol))
    off = [m for m in fm[i0:i1] if m < em[-1] + tol and not numpy.any(numpy.abs(em - m) < tol)]
    if off:
        raise ValueError(
            f"Forecast {name} ({window}): magnitude bins {off} are not testing bin edges"
        )
    if i0 == 0 and i1 == fm.size and not space.per_cell:
        return forecast

    if i0 or i1 < fm.size:
        log.info(
            f"Forecast {name} ({window}): {i0} magnitude bins below and {fm.size - i1} above"
            f" the testing range dropped"
        )
    rates = numpy.array(forecast.data[:, i0:i1], dtype=float)
    if space.per_cell:
        mid = forecast.region.midpoints()
        idx = space.region.get_index_of(mid[:, 0], mid[:, 1])
        if space.mask is not None:
            rates[space.mask[idx]] = 0.0
        if space.mc is not None:
            mc = space.mc[idx][:, None]
            rates[(fm[i0:i1][None, :] < mc - tol) & ~numpy.isnan(mc)] = 0.0
    return GriddedForecast(
        name=name,
        data=rates,
        region=copy.deepcopy(forecast.region),
        magnitudes=fm[i0:i1],
        start_time=forecast.start_time,
        end_time=forecast.end_time,
    )
