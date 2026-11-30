from dataclasses import dataclass
import inspect
import math

import torch


Box = tuple[float, float, float, float]  # xmin, xmax, ymin, ymax
Point = tuple[float, float]


def in_box(xy: torch.Tensor, box: Box) -> torch.Tensor:
    """Tests points against a box.

    :param xy: Points of shape (n, 2).
    :param box: (xmin, xmax, ymin, ymax).
    :return: Mask of shape (n,).
    """
    xmin, xmax, ymin, ymax = box
    x, y = xy[:, 0], xy[:, 1]
    return (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)


def union_box(a: Box, b: Box) -> Box:
    """Computes the bounding box of two boxes.

    :param a: First box.
    :param b: Second box.
    :return: Their bounding box.
    """
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


@dataclass(frozen=True)
class Domain:
    """Valid region as a union of boxes, with a centre-line route from S_0 to A."""

    name: str
    source: Box
    target: Box
    boxes: tuple[Box, ...]  # must contain source and target
    route: tuple[Point, ...]

    def __post_init__(self):
        """Validates the route and boxes."""
        if len(self.route) < 2:
            raise ValueError("a route needs at least two points")

        if len(self.boxes) == 0:
            raise ValueError("a domain needs at least one valid box")

    def contains(self, xy: torch.Tensor) -> torch.Tensor:
        """Tests points against the valid region.

        :param xy: Points of shape (n, 2).
        :return: Mask of shape (n,).
        """
        inside = torch.zeros(len(xy), dtype=torch.bool, device=xy.device)
        for box in self.boxes:
            inside = inside | in_box(xy, box)

        return inside

    def in_target(self, xy: torch.Tensor) -> torch.Tensor:
        """Tests points against A.

        :param xy: Points of shape (n, 2).
        :return: Mask of shape (n,).
        """
        return in_box(xy, self.target)

    @property
    def span(self) -> Box:
        """:return: Bounding box of S_0 and A."""
        return union_box(self.source, self.target)

    def crossed(self, xy: torch.Tensor) -> torch.Tensor:
        """Tests points for the forbidden space between S_0 and A, which only a shortcut reaches.

        :param xy: Points of shape (n, 2).
        :return: Mask of shape (n,).
        """
        return in_box(xy, self.span) & ~self.contains(xy)

    @property
    def geodesic_length(self) -> float:
        """:return: Length of the route."""
        return sum(math.dist(a, b) for a, b in zip(self.route[:-1], self.route[1:]))

    @property
    def euclidean_distance(self) -> float:
        """:return: Straight-line distance between the route's ends."""
        return math.dist(self.route[0], self.route[-1])

    @property
    def detour_ratio(self) -> float:
        """:return: Geodesic over Euclidean length; 1 means a state cost has nothing to discriminate."""
        return self.geodesic_length / max(self.euclidean_distance, 1e-9)

    def progress(self, xy: torch.Tensor) -> torch.Tensor:
        """Computes the normalised arclength of the projection onto the route, from S_0's mouth.

        :param xy: Points of shape (n, 2).
        :return: Progress in [0, 1].
        """
        best = torch.full((len(xy),), float("inf"), device=xy.device)
        arc = torch.zeros(len(xy), device=xy.device)
        travelled = 0.0

        for a, b in zip(self.route[:-1], self.route[1:]):
            pa = torch.tensor(a, device=xy.device, dtype=xy.dtype)
            pb = torch.tensor(b, device=xy.device, dtype=xy.dtype)
            seg = pb - pa
            length = float(seg.norm().clamp_min(1e-9))
            t = (((xy - pa) @ seg) / (length ** 2)).clamp(0, 1)
            d = (xy - (pa + t[:, None] * seg)).norm(dim=1)
            closer = d < best
            best = torch.where(closer, d, best)
            arc = torch.where(closer, travelled + t * length, arc)
            travelled += length

        # The first segment lies inside S_0
        mouth = math.dist(self.route[0], self.route[1])
        return ((arc - mouth) / max(self.geodesic_length - mouth, 1e-9)).clamp(0, 1)

    def wall_thickness(self, samples: int = 4001) -> float:
        """Measures the longest forbidden stretch b on the straight line from S_0 to A.

        :param samples: Points checked along the line.
        :return: b, or 0 if the line is valid throughout.
        """
        a = torch.tensor(self._centre(self.source))
        b = torch.tensor(self._centre(self.target))
        ts = torch.linspace(0.0, 1.0, samples)
        line = a + ts[:, None] * (b - a)
        blocked = ~self.contains(line)

        longest = run = 0
        for flag in blocked.tolist():
            run = run + 1 if flag else 0
            longest = max(longest, run)

        return longest / (samples - 1) * float((b - a).norm())

    def required_steps(self, detect: float = 0.9) -> int:
        """Computes the dispersal increments n that see the wall, from the detection rate min(1, (n-1) b / d).

        :param detect: Target detection probability.
        :return: Number of increments; 1 when there is no wall.
        """
        b = self.wall_thickness()
        if b <= 0:
            return 1

        d = math.dist(self._centre(self.source), self._centre(self.target))
        return max(2, math.ceil(1 + detect * d / b))

    @staticmethod
    def _centre(box: Box) -> Point:
        """Computes the centre of a box.

        :param box: (xmin, xmax, ymin, ymax).
        :return: (x, y).
        """
        xmin, xmax, ymin, ymax = box
        return (0.5 * (xmin + xmax), 0.5 * (ymin + ymax))

    @property
    def view_extent(self) -> Box:
        """:return: Plotting window around all boxes."""
        xs = [v for box in self.boxes for v in box[:2]]
        ys = [v for box in self.boxes for v in box[2:]]
        return (min(xs) - 0.5, max(xs) + 0.5, min(ys) - 0.5, max(ys) + 0.5)


def _source_box(x0: float, s: float) -> Box:
    """Computes S_0, shared by every family so one checkpoint serves all.

    :param x0: Right edge of S_0.
    :param s: Island size.
    :return: The box.
    """
    return (x0 - s, x0, -s / 2, s / 2)


def corridor(width: float, length: float, island: float = 1.0, x0: float = -1.5) -> Domain:
    """Builds S_0 and A on the x-axis joined by a channel; detour ratio 1, so it is the control.

    :param width: Channel width; 0 gives islands.
    :param length: Channel length.
    :param island: Island size.
    :param x0: Right edge of S_0.
    :return: The domain.
    """
    s = island
    src = _source_box(x0, s)
    x1 = x0 + length
    tgt = (x1, x1 + s, -s / 2, s / 2)
    boxes = [src, tgt]
    if width > 0:
        boxes.insert(1, (x0, x1, -width / 2, width / 2))

    route = ((x0 - s / 2, 0.0), (x0, 0.0), (x1, 0.0), (x1 + s / 2, 0.0))
    name = "corridor" if width > 0 else "islands"
    return Domain(name=name, source=src, target=tgt, boxes=tuple(boxes), route=route)


def islands(length: float, island: float = 1.0, x0: float = -1.5) -> Domain:
    """Builds two disconnected islands, so no valid route exists.

    :param length: Gap between the islands.
    :param island: Island size.
    :param x0: Right edge of S_0.
    :return: The domain.
    """
    return corridor(0.0, length, island, x0)


def hook(width: float, length: float, gap: float, island: float = 1.0, x0: float = -1.5) -> Domain:
    """Builds A above S_0, Euclidean-near but reachable only by going right, up and back left.

    :param width: Arm width.
    :param length: Arm length.
    :param gap: Vertical gap between S_0 and A.
    :param island: Island size.
    :param x0: Right edge of S_0.
    :return: The domain.
    """
    s, w = island, width
    if w <= 0:
        raise ValueError("the hook needs a positive width: its point is that a valid detour exists")

    if gap <= 0:
        raise ValueError(f"gap must be positive, got {gap}")

    src = _source_box(x0, s)
    y0 = s / 2 + gap
    tgt = (x0 - s, x0, y0, y0 + s)
    h = y0 + s / 2
    boxes = (
        src,
        (x0, x0 + length, -w / 2, w / 2),                   # arm out
        (x0 + length - w, x0 + length, -w / 2, h + w / 2),  # riser
        (x0 - s, x0 + length, h - w / 2, h + w / 2),        # arm back
        tgt,
    )
    xr = x0 + length - w / 2
    route = ((x0 - s / 2, 0.0), (xr, 0.0), (xr, h), (x0 - s / 2, h))
    return Domain(name="hook", source=src, target=tgt, boxes=boxes, route=route)


def switchback(
    folds: int,
    width: float,
    length: float,
    gap: float,
    island: float = 1.0,
    x0: float = -1.5,
) -> Domain:
    """Builds a serpentine of `folds` rungs above S_0 with A on top; more folds raise the detour ratio.

    :param folds: Number of rungs; the ratio is monotone only at fixed parity.
    :param width: Rung and riser width.
    :param length: Rung length.
    :param gap: Vertical spacing of rungs.
    :param island: Island size.
    :param x0: Right edge of S_0.
    :return: The domain.
    """
    if folds < 1:
        raise ValueError(f"folds must be at least 1, got {folds}")

    if width <= 0 or gap <= 0:
        raise ValueError("switchback needs positive width and gap")

    s, w = island, width
    src = _source_box(x0, s)
    left, right = x0, x0 + length

    boxes: list[Box] = [src, (x0, right + w / 2, -w / 2, w / 2)]  # S_0 and the arm out
    route: list[Point] = [(x0 - s / 2, 0.0)]

    # Sides alternate, with the last riser on the right so a final rung leads back above S_0
    prev_y = 0.0
    for k in range(folds):
        y = s / 2 + gap * (k + 1)
        riser_x = right if (folds - 1 - k) % 2 == 0 else left
        boxes.append((riser_x - w / 2, riser_x + w / 2, prev_y - w / 2, y + w / 2))  # riser
        boxes.append((left - w / 2, right + w / 2, y - w / 2, y + w / 2))            # rung
        route.append((riser_x, prev_y))
        route.append((riser_x, y))
        prev_y = y

    # Always finish above S_0, so A stays Euclidean-near the source whatever the fold count
    end_x = left
    top = prev_y + gap
    boxes.append((end_x - w / 2, end_x + w / 2, prev_y - w / 2, top + s / 2))  # final riser
    tgt = (end_x - s / 2, end_x + s / 2, top, top + s)
    boxes.append(tgt)
    if route[-1] != (end_x, prev_y):
        route.append((end_x, prev_y))

    route.append((end_x, top + s / 2))

    return Domain(name=f"switchback{folds}", source=src, target=tgt,
                  boxes=tuple(boxes), route=tuple(route))


FAMILIES = {
    "corridor": corridor,
    "islands": islands,
    "hook": hook,
    "switchback": switchback,
}


def build(name: str, **kwargs) -> Domain:
    """Builds a domain by family name, ignoring arguments the family does not take.

    :param name: Family name in FAMILIES.
    :param kwargs: Geometry arguments.
    :return: The domain.
    """
    if name not in FAMILIES:
        raise ValueError(f"unknown domain family {name!r}; have {sorted(FAMILIES)}")

    fn = FAMILIES[name]
    allowed = set(inspect.signature(fn).parameters)
    return fn(**{k: v for k, v in kwargs.items() if k in allowed})
