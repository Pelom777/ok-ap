"""Building management session shared by dispatch and read-only queue probes."""

from collections.abc import Callable, Collection
from dataclasses import dataclass

from ok.feature.Box import Box

from src.core.base_game_task import BaseGameTask
from src.data.home_buildings import HomeBuilding
from src.home.buildings import BuildingNavigator
from src.home.forge import ForgePanel
from src.home.production import ProductionPanel, find_claim_baskets


@dataclass(frozen=True, slots=True)
class BuildingObservation:
    """Instance numbers are zero-based within each building's index."""

    building: HomeBuilding
    number: int
    page: int
    card: Box
    free_slots: int
    baskets: int = 0


class BuildingSession:
    """Reuse list positions and a confirmed open panel until leave()."""

    def __init__(self, task: BaseGameTask, navigator: Callable[[BaseGameTask], BuildingNavigator] = BuildingNavigator):
        self.task = task
        self._navigator = navigator
        self.nav: BuildingNavigator | None = None
        self.locations: dict[HomeBuilding, list[tuple[int, Box]]] = {}
        self.page = 0
        self.current: tuple[HomeBuilding, int] | None = None
        self._needs_close = False

    def _index(self, targets: set[HomeBuilding]) -> None:
        if self.nav is None:
            self.nav = self._navigator(self.task)
        else:
            self.close_panel()
            if self.page:
                self.nav.seek(self.page, 0)
                self.page = 0
        result = self.nav.index_buildings(targets, exhaustive=True)
        for building in targets:
            self.locations[building] = result.locations.get(building, [])
        self.page = result.page

    def open(self, building: HomeBuilding, number: int, target_page: int, card: Box) -> None:
        location = building, number
        if self.current == location:
            return
        if self.nav is None:
            self.nav = self._navigator(self.task)
            self.nav.ensure_list()
        self.close_panel()
        self.nav.seek(self.page, target_page)
        self.page = target_page
        # An interrupted open may already have entered the detail page.
        self._needs_close = True
        self.nav.open(building, card)
        self.current = location

    def probe(self, building: HomeBuilding, number: int, page: int, card: Box) -> BuildingObservation:
        """Read one queue and leave its panel open. On failure let the caller decide when to leave."""
        self.open(building, number, page, card)
        assert self.nav is not None
        try:
            if building == HomeBuilding.FORGE:
                _, free, baskets = ForgePanel(self.nav).read_queue()
            else:
                frame, free = ProductionPanel(self.nav, building).read_queue("free production slots")
                baskets = 0 if free else len(find_claim_baskets(self.task, frame))
            return BuildingObservation(building, number, page, card, free, baskets)
        except BaseException:
            self.current = None
            raise

    def probe_all(
        self, targets: Collection[HomeBuilding], *, keep_last_open: bool = False
    ) -> dict[HomeBuilding, list[BuildingObservation]]:
        """Refresh the full target index, then probe each instance in index order."""
        observations = {building: [] for building in targets}
        if not observations:
            return observations
        self._index(set(observations))
        for building, rows in observations.items():
            for number, (page, card) in enumerate(self.locations[building]):
                rows.append(self.probe(building, number, page, card))
        if not keep_last_open:
            self.close_panel()
        return observations

    def close_panel(self) -> None:
        try:
            if self._needs_close:
                assert self.nav is not None
                self.nav.close()
        finally:
            self.current = None
            self._needs_close = False

    def leave(self) -> None:
        try:
            self.close_panel()
            if self.nav is not None:
                self.nav.leave_to_home()
        finally:
            self.nav = None
            self.locations.clear()
            self.page = 0
