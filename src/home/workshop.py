"""Select the planned ingredients and verify production starts and free slots."""

from src.data.home_orders import BACKPACK_ITEMS, FOOD_PRIORITIES
from src.home.production import (
    ProductionPanel,
    apply_material_choice,
    open_material_picker,
)
from src.home.reading import HomeReadError
from src.image.home_items import detail_area, item_score, reference_frame
from src.image.home_recipes import ingredient_grade, material_choice_info, product_grade
from src.image.stability import hamming_distance, perceptual_hash

MATERIAL_CENTERS = ((1298, 361), (1349, 466), (1492, 495), (1612, 484))


class Workshop:
    def __init__(self, panel: ProductionPanel):
        self.panel = panel
        self.task = panel.task
        self.building = panel.building

    def _picker(self, recipe, index=0):
        return open_material_picker(self.panel, recipe, MATERIAL_CENTERS[index])

    def _select(self, x, recipe, icon=None):
        def valid(frame, column):
            return icon is None or item_score(detail_area(frame, (column, 420, 102)), icon) >= 0.62

        return apply_material_choice(self.panel, recipe, x, valid=valid)

    @staticmethod
    def _wood_matches(frame, item):
        return item_score(detail_area(frame, (1298, 361, 66)), BACKPACK_ITEMS[item].icon) > 0.65

    def _choose_wood(self, frame, recipe, target):
        if self._wood_matches(frame, target):
            return frame
        picker = self._picker(recipe)
        for x in (879, 1027):
            if item_score(detail_area(picker, (x, 420, 102)), BACKPACK_ITEMS[target].icon) >= 0.7:
                return self._select(x, recipe, BACKPACK_ITEMS[target].icon)
        raise HomeReadError(f"Wood option not found: {target}")

    def _scroll_options(self, first):
        def icons(frame):
            return perceptual_hash(reference_frame(frame)[380:462, 560:1330])

        baseline = icons(first)
        for frame in self.task.loop(5, raise_if_time_out=False):
            if frame is None or not material_choice_info(frame):
                continue
            if hamming_distance(baseline, icons(frame)) > 3:
                return frame
            self.task.swipe(
                round(0.626 * self.task.width),
                round(0.407 * self.task.height),
                round(0.274 * self.task.width),
                round(0.407 * self.task.height),
                450,
            )
            self.task.sleep(0.4)
        raise HomeReadError("Material list did not move")

    def _choose_grade(self, recipe, grade, priority, ingredients):
        # The game prefills from live stock. Only the plan accounts for the whole batch and other requests.
        frame = self.panel.refresh_quality(recipe, priority or ("low" if grade <= 2 else "high"))
        for index, expected, item_id in ingredients:
            if ingredient_grade(frame, index) == expected:
                continue
            picker = self._picker(recipe, index)
            x = 953 + (expected - 3) * 148
            icon = BACKPACK_ITEMS[item_id].icon
            if item_score(detail_area(picker, (x, 420, 102)), icon) < 0.62:
                raise HomeReadError("Cannot identify the requested food ingredient")
            frame = self._select(x, recipe, icon)
            if ingredient_grade(frame, index) != expected:
                raise HomeReadError("Could not verify selected ingredient grade")

    def _choose_material(self, index, key, recipe):
        picker = self._picker(recipe, index)
        for page, columns in enumerate(((625, 772, 920, 1068, 1215), (692, 840, 987, 1134, 1282))):
            if page:
                picker = self._scroll_options(picker)
            for x in columns:
                if item_score(detail_area(picker, (x, 420, 102)), BACKPACK_ITEMS[key].icon) >= 0.7:
                    self._select(x, recipe, BACKPACK_ITEMS[key].icon)
                    return
        raise HomeReadError(f"Material not found: {key}")

    def select_materials(self, frame, recipe, item, inputs):
        """Select explicit stacks. The returned check is evaluated again on each start preview."""
        priority = FOOD_PRIORITIES.get(item)
        grade = BACKPACK_ITEMS[item].grade if not priority and len(recipe.products) > 1 else 0
        ingredients = []
        flexible = []
        for index, (slot, (key, count)) in enumerate(zip(recipe.ingredients, inputs, strict=True)):
            if not any((o.item.item_id, o.count) == (key, count) for o in slot.options):
                raise HomeReadError("Material does not match the selected recipe")
            if slot.affects_quality:
                ingredients.append((index, BACKPACK_ITEMS[key].grade, key))
            elif slot.material_group:
                # The picker places interchangeable materials before fixed slots.
                flexible.append(key)

        if grade or priority:
            self._choose_grade(recipe, grade, priority, ingredients)
        for index, key in enumerate(flexible):
            if item == 350006:
                self._choose_wood(frame, recipe, key)
            else:
                self._choose_material(index, key, recipe)

        def selection_ok(current):
            if any(ingredient_grade(current, i) != g for i, g, _ in ingredients):
                return False
            if priority:
                return bool(product_grade(current))
            if grade:
                return product_grade(current) == grade
            return all(
                item_score(detail_area(current, (*MATERIAL_CENTERS[i], 66)), BACKPACK_ITEMS[key].icon) > 0.65
                for i, key in enumerate(flexible)
            )

        return selection_ok
