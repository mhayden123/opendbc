# Render OpenPilot's road lanes on the Honda Bosch radarless dash
from dataclasses import dataclass

import numpy as np

NUM_INDICES = 10
OFFSETS_PER_INDEX = 4
NUM_PTS = NUM_INDICES * OFFSETS_PER_INDEX  # 40 lateral offsets, near->far

# LANE_PATH is a 40-point path: each point is a lateral offset from the car's center line at a
# look-ahead distance (up to 100 m). All zeros = perfectly straight lane ahead.
# The message encodes these 40 offsets as 10 MUX indices x 4 offsets each. The camera repeats every index
# across 4 redundant banks: MUX = index + bank*16
# We cycle all 40 MUX values bank-major at ~50 Hz so each index refreshes evenly.
# MUX values: 1-10, 17-26, 33-42, 49-58
# logical index = (mux-1) % 16.
MUX_CYCLE = tuple(idx + bank * 16 for bank in range(4) for idx in range(1, NUM_INDICES + 1))

OFFSET_UNAVAILABLE = 2047  # camera's "no point" sentinel (12-bit signed max)
OFFSET_VALID_MAX = 2046    # clamp real offsets below the sentinel

# Slew-rate limit on the displayed path: the model's lane prediction can jump frame-to-frame when it
# is uncertain, and the dash lanes jump with it. Cap how far each displayed offset may move per
# update so a full swing from center (0) to full scale (OFFSET_VALID_MAX, max turn) takes
# SLEW_FULL_SCALE_SECONDS. The carcontroller refits the path at 50 Hz on both the radarless
# (frame % 2 == 0) and CAN FD (radar 50 Hz tick) paths.
SLEW_UPDATE_RATE_HZ = 50.0
SLEW_FULL_SCALE_SECONDS = 2.0  # center -> max turn takes this long
SLEW_MAX_STEP = OFFSET_VALID_MAX / (SLEW_FULL_SCALE_SECONDS * SLEW_UPDATE_RATE_HZ)  # raw units per update

D_NEAR = 2.0
D_MAX = 100.0
LOOKAHEAD = np.linspace(D_NEAR, D_MAX, NUM_PTS)               # look-ahead distance of each offset
# Radarless far-field boost: on 4 daytime stretches (2 drives, 2025 Civic Hybrid) openpilot's dash lane bent ~10% less
# than the stock camera's at the camera's drawn tip (~17% less above 27 m/s). +10% ramped in over 30-50 m brings
# that to ~1.0 overall (0.92 above 27 m/s) and leaves short, sharp low-speed curves (tips at ~25-32 m) as they were.
RADARLESS_FAR_BOOST = 0.10
RADARLESS_BOOST_D0 = 30.0  # m, boost starts
RADARLESS_BOOST_D1 = 50.0  # m, full boost from here out


def radarless_boost(d):
  """Radarless far-field gain factor at look-ahead distance d (m); scalar or array."""
  ramp = np.clip((np.asarray(d, dtype=float) - RADARLESS_BOOST_D0) / (RADARLESS_BOOST_D1 - RADARLESS_BOOST_D0), 0.0, 1.0)
  return 1.0 + RADARLESS_FAR_BOOST * ramp


# raw units per meter of lateral (radarless dash encoding)
GAIN_RADARLESS = (6.27 + 0.0106 * LOOKAHEAD + 0.000354 * LOOKAHEAD ** 2) * radarless_boost(LOOKAHEAD)
# CAN FD: fit per look-ahead index by regressing the stock radar's raw offsets against modelV2's
# lane-center lateral over the same drive (factory ACC lanes route 3792d010590cb83a|00000107, 187
# paired sweeps, lane-line probs >= 0.4): the stock encoding uses ~29-37 raw/m over the rendered
# 2-55 m, ~4.6-5.1x the radarless law, which is why openpilot's lanes rendered noticeably flatter
# than factory. Correlation with the model lateral rises 0.6 -> 0.96 with distance; the quadratic
# below is the correlation-weighted fit of the per-index gains.
GAIN_CANFD = 29.3 + 0.243 * LOOKAHEAD - 0.00228 * LOOKAHEAD ** 2

def curve_boost(d: float) -> float:
  """CAN FD only: ratio of the stock-fit gain law to the original (unboosted) radarless one at look-ahead distance d.

  The HUD lead marker's LAT_SCALE was tuned on-car against lanes rendered with the radarless
  (flatter) law; scaling the lead's lateral by this ratio at the lead's distance keeps the
  marker on the lane now that CAN FD lanes carry the full stock curvature."""
  d = min(max(float(d), D_NEAR), D_MAX)
  return (29.3 + 0.243 * d - 0.00228 * d ** 2) / (6.27 + 0.0106 * d + 0.000354 * d ** 2)


LANE_LINE_ON = 3            # LEFT_LANE / RIGHT_LANE shown value
LANE_LENGTH_MAX_VALUE = 33  # full dash reach (have not seen/tested higher)

# LKAS_HUD_2.LANE_WIDTH: the camera's measured lane width, LANE_WIDTH_SCALE m per count, 0 while the lanes are off.
# Decoded from the stock camera on a 2025 Civic Hybrid (bus 2, lanes shown, 3 drives): raw 25-40 tracks modelV2's
# ego-lane width at 10-20 m at 0.1 m/count, the camera reading a steady ~0.23 m narrower (inferred: it measures between
# the inner paint edges, the model between line centers). It steps one count at a time, a few times a minute, and holds
# steady in town where the model's near width wanders: hence the confidence gate and the slow smoothing.
# Settings below were chosen by replaying this fitter against the camera (39 min, highway + town): 54% exact / 93% within
# one count (fixed 32: 11% / 53%); on 63 min not used for tuning (highway, town, night): 37% / 76% (fixed 32: 12% / 56%).
# Above 22 m/s its mean error is about a third of fixed 32's; below 15 m/s it is no better than fixed 32.
LANE_WIDTH_SCALE = 0.1           # m per count
LANE_WIDTH_CAMERA_OFFSET = -0.26  # m, stock camera width minus modelV2 width
LANE_WIDTH_RAW_MIN = 25          # stock range seen with lanes shown: 25-40
LANE_WIDTH_RAW_MAX = 40
LANE_WIDTH_HYST = 0.75           # counts the smoothed width must move before the sent value steps
LANE_WIDTH_M_DEFAULT = 3.5       # m (modelV2 line-to-line) before the first measurement: sends the old fixed 32
LANE_WIDTH_M_MIN = 2.5           # reject single-frame model widths outside a plausible lane
LANE_WIDTH_M_MAX = 4.5
LANE_WIDTH_TAU = 10.0            # s, smoothing time constant (exponential, at SLEW_UPDATE_RATE_HZ)
LANE_WIDTH_X_NEAR = 10.0         # m, measure the width over this look-ahead window
LANE_WIDTH_X_FAR = 20.0
LANE_WIDTH_MIN_PROB = 0.7        # both line probs must reach this for a frame to update the width

# Dash lane (from modelV2): per-side line confidence -> lane center + draw length
DASH_PATH_PROB_ON = 0.25         # lane-line existence prob to start drawing
DASH_PATH_PROB_OFF = 0.10        # ... and to keep drawing (hysteresis)
DASH_PATH_FULL_LEN_SPEED = 27.0  # m/s for full draw length
DASH_PATH_LEAD_FULL_DIST = 70.0  # m lead distance for full draw length
DASH_PATH_MIN_REACH = 0.15       # min draw fraction (short stub when stopped / low speed)

# Radarless: straighten the drawn lane as the wheel winds up. In tight turns the stock camera's path barely bends
# within its drawn length, while the model's lane does: our outer line then swept across the car's straight-ahead
# track ~17-20 m out, which the dash shows as the car sitting on that line (2025 Civic Hybrid, 362 turns from
# December 2026 drives, |wheel| >= 45 deg: right turns 69% of our drawn frames vs the camera's 13%, left 54% vs 29%).
# Scaling the path's bend (each offset minus the 2 m one) by 1 at <= LO, 0 at >= HI, linear between, gives 16% / 27% on
# the same frames and follows the camera's turn path to within ~0.3 m out to 25 m (47 turns from October 2026, not used
# to pick LO/HI: 6% / 6% vs the camera's 4% / 22%). The 2 m offset is kept, so drifting onto a line still shows.
# LO is ~5 m/s^2 of lateral acceleration at 25 m/s, so highway curves keep the full bend.
DASH_TURN_FLAT_ANGLE_LO = 20.0   # deg steering wheel: full model bend up to here
DASH_TURN_FLAT_ANGLE_HI = 90.0   # deg: drawn straight from here


def _encode(lat, canfd: bool):
  # lane-center lateral (m, +right as in modelV2) at each LOOKAHEAD -> raw offsets; stock offsets are +left,
  # so stock offset = -gain * OP lateral (sign confirmed against the stock radarless camera)
  gain = GAIN_CANFD if canfd else GAIN_RADARLESS
  raw = np.clip(np.round(-gain * np.asarray(lat, dtype=float)), -OFFSET_VALID_MAX, OFFSET_VALID_MAX)
  return [int(v) for v in raw]


def encode_lane_path(x, y, canfd: bool = False):
  """OP lane center (x, y arrays, m, +right) -> 40 raw offsets. All-unavailable if the lane doesn't reach D_MAX."""
  x = np.asarray(x, dtype=float)
  y = np.asarray(y, dtype=float)
  if x.size < 2 or x.max() < D_MAX:
    return [OFFSET_UNAVAILABLE] * NUM_PTS
  return _encode(np.interp(LOOKAHEAD, x, y), canfd)


# Stock CAN FD radar LANE_PATH behavior (decoded from MDX factory ACC logs with lane lines displayed):
# the path is always a contiguous valid prefix terminated in-band with OFFSET_UNAVAILABLE, at most 24 of
# the 40 points are ever valid (typically 22-23), and the "no lane" idle is 6 valid zero offsets — never
# all-unavailable. There is no LKAS_HUD_2 on this platform, so the dash derives the drawn lane length
# from the in-band terminator; a never-terminated 40-point path renders nothing.
CANFD_MAX_VALID_PTS = 23
CANFD_MIN_VALID_PTS = 6
CANFD_IDLE_OFFSETS = [0] * CANFD_MIN_VALID_PTS + [OFFSET_UNAVAILABLE] * (NUM_PTS - CANFD_MIN_VALID_PTS)

# Stock valid-point count is a linear function of ego speed alone: len = 6.74 + 0.862*vEgo (m/s), clamped
# to [6, 23]. Fit from the factory lanes-on route (~1200 RADAR_LEAD frames vs wheel speed; residuals flat
# against lead distance, so no lead term). At city speed this is roughly double a plain 23*vEgo/27 ramp
# (e.g. 16 points at 38 km/h where the ramp gives 9); matching it matters because the dash never rendered
# openpilot's shorter-than-stock paths.
CANFD_LEN_INTERCEPT = 6.74
CANFD_LEN_SLOPE = 0.862  # points per m/s


def canfd_lane_length(dash_lane) -> int:
  """Valid-point count of the stock-form path. The stock radar mirrors this in RADAR_LEAD's
  LANE_PATH_LENGTH signal (6 when idle), which the dash cross-checks against the in-band terminator."""
  if dash_lane.reach <= 0.0 or dash_lane.offsets[0] == OFFSET_UNAVAILABLE:
    return CANFD_MIN_VALID_PTS
  n = round(CANFD_LEN_INTERCEPT + CANFD_LEN_SLOPE * dash_lane.v_ego)
  return max(CANFD_MIN_VALID_PTS, min(CANFD_MAX_VALID_PTS, n))


def canfd_lane_offsets(dash_lane) -> list[int]:
  """Reshape a DashLane's 40 offsets into the stock CAN FD radar form: a terminated valid prefix whose
  length scales with reach, or the stock idle pattern when there is nothing to draw."""
  if dash_lane.reach <= 0.0 or dash_lane.offsets[0] == OFFSET_UNAVAILABLE:
    return CANFD_IDLE_OFFSETS
  n_valid = canfd_lane_length(dash_lane)
  return list(dash_lane.offsets[:n_valid]) + [OFFSET_UNAVAILABLE] * (NUM_PTS - n_valid)


def create_lane_path(packer, bus, offsets, mux):
  """Pack one LANE_PATH frame for `mux` (one of MUX_CYCLE) from the 40-offset array."""
  base = ((mux - 1) % 16) * OFFSETS_PER_INDEX
  values = {
    "MUX": mux,
    "PATH_OFFSET_1": offsets[base + 0],
    "PATH_OFFSET_2": offsets[base + 1],
    "PATH_OFFSET_3": offsets[base + 2],
    "PATH_OFFSET_4": offsets[base + 3],
  }
  return packer.make_can_msg("LANE_PATH", bus, values)


def _clamp_width_raw(raw: float) -> int:
  return max(LANE_WIDTH_RAW_MIN, min(LANE_WIDTH_RAW_MAX, round(raw)))


def lane_width_raw(width_m: float) -> int:
  """modelV2 lane width (m) -> the LKAS_HUD_2.LANE_WIDTH counts the stock camera would send, clamped."""
  return _clamp_width_raw((width_m + LANE_WIDTH_CAMERA_OFFSET) / LANE_WIDTH_SCALE)


LANE_WIDTH_RAW_DEFAULT = lane_width_raw(LANE_WIDTH_M_DEFAULT)


def create_lkas_hud_2(packer, bus, counter_2, reach=1.0, lane_cross=0, left_line=True, right_line=True,
                      lane_width_raw=LANE_WIDTH_RAW_DEFAULT):
  """Pack one LKAS_HUD_2 frame enabling the dash lane lines. `lane_width_raw` in LANE_WIDTH counts."""
  lane_length = max(0, min(LANE_LENGTH_MAX_VALUE, round(reach * LANE_LENGTH_MAX_VALUE)))
  shown = lane_length > 0   # no length -> drop the lane lines
  values = {
    "COUNTER_2": counter_2,
    "SET_ME_X01": 1,
    # stock sends 0 with the lanes off and the measured width with them on
    "LANE_WIDTH": _clamp_width_raw(lane_width_raw) if shown else 0,
    "LEFT_LANE": LANE_LINE_ON if (shown and left_line) else 0,
    "RIGHT_LANE": LANE_LINE_ON if (shown and right_line) else 0,
    "LEFT_LANE_CROSSED": 1 if (shown and lane_cross < 0) else 0,
    "RIGHT_LANE_CROSSED": 1 if (shown and lane_cross > 0) else 0,
    "LANE_LENGTH": lane_length,
  }
  return packer.make_can_msg("LKAS_HUD_2", bus, values)


# ---- Fit dash lane from modelV2 ---------------------------------------------------------------

def _line_trusted(prob, was_on):
  # hysteresis to prevent flicker
  return prob >= (DASH_PATH_PROB_OFF if was_on else DASH_PATH_PROB_ON)


def measure_lane_width(x, yl, yr):
  """Ego-lane width (m) from the left/right line y (modelV2, +right) over LANE_WIDTH_X_NEAR..FAR, or None if
  the lines don't cover that window or the width is implausible (merges, gores, model glitches)."""
  near = (x >= LANE_WIDTH_X_NEAR) & (x <= LANE_WIDTH_X_FAR)
  if not near.any():
    return None
  gap = yr[near] - yl[near]
  width = float(gap.sum() / gap.size)
  return width if LANE_WIDTH_M_MIN <= width <= LANE_WIDTH_M_MAX else None


def turn_bend_scale(steer_deg: float) -> float:
  """Share of the model's lane bend to draw at this steering-wheel angle (deg, either sign): 1 -> 0 over LO..HI."""
  ramp = (abs(steer_deg) - DASH_TURN_FLAT_ANGLE_LO) / (DASH_TURN_FLAT_ANGLE_HI - DASH_TURN_FLAT_ANGLE_LO)
  return 1.0 - min(max(ramp, 0.0), 1.0)


def straighten_in_turn(x, y, steer_deg: float):
  """Lane center y (m) with its bend beyond D_NEAR scaled by turn_bend_scale(steer_deg); the D_NEAR offset is kept."""
  s = turn_bend_scale(steer_deg)
  if s >= 1.0:
    return y
  y0 = float(np.interp(D_NEAR, x, y))
  return y0 + s * (np.asarray(y, dtype=float) - y0)


def select_lane_render(model, prev_left, prev_right, lane_width=LANE_WIDTH_M_DEFAULT):
  """Dash lane-center (x, y arrays) + which ego lines to draw + this frame's width measurement (m, None unless
  both lines are trusted and at least LANE_WIDTH_MIN_PROB), from per-side model confidence. `model` = modelV2;
  `lane_width` (m) places the center when only one line is trusted."""
  lls, probs = model.laneLines, model.laneLineProbs
  if len(lls) < 3 or len(probs) < 3 or len(lls[1].x) == 0:
    return None, None, False, False, None

  left = _line_trusted(probs[1], prev_left)
  right = _line_trusted(probs[2], prev_right)
  x = np.array(lls[1].x)
  yl, yr = np.array(lls[1].y), np.array(lls[2].y)
  width = None
  if left and right:
    y = (yl + yr) / 2.0
    if min(probs[1], probs[2]) >= LANE_WIDTH_MIN_PROB:
      width = measure_lane_width(x, yl, yr)
  elif right:
    y = yr - lane_width / 2.0
  elif left:
    y = yl + lane_width / 2.0
  else:
    return None, None, False, False, None
  return x, y, left, right, width


@dataclass
class DashLane:
  offsets: list[int]   # 40 raw LANE_PATH offsets (all OFFSET_UNAVAILABLE when blank)
  reach: float         # rendered length fraction (0 = draw nothing)
  left_line: bool
  right_line: bool
  lane_cross: int = 0
  v_ego: float = 0.0   # m/s at fit time; drives the CAN FD valid-point count (stock law is speed-only)
  lane_width: float = LANE_WIDTH_M_DEFAULT  # m, smoothed modelV2 ego-lane width (line center to line center)
  lane_width_raw: int = LANE_WIDTH_RAW_DEFAULT  # radarless LKAS_HUD_2.LANE_WIDTH counts (camera-equivalent, hysteresis)


class LanePathFitter:
  """Builds OP's lane-center path from modelV2 for the radarless dash, holding per-side line hysteresis."""
  def __init__(self):
    self._left_on = False
    self._right_on = False
    self._displayed = None  # slewed float copy of the 40 raw offsets currently on the dash
    # smoothed lane width (m). Updated only from frames where both lines are confident (LANE_WIDTH_MIN_PROB);
    # held otherwise, so a one-line stretch keeps using the last measured width rather than a fixed guess.
    self._width = LANE_WIDTH_M_DEFAULT
    self._width_raw = LANE_WIDTH_RAW_DEFAULT
    self._width_alpha = 1.0 / (LANE_WIDTH_TAU * SLEW_UPDATE_RATE_HZ)

  def _update_width(self, width):
    if width is not None:
      self._width += self._width_alpha * (width - self._width)
    # step the sent value only once the smoothed width is clearly nearer another count (no flicker at x.5)
    target = (self._width + LANE_WIDTH_CAMERA_OFFSET) / LANE_WIDTH_SCALE
    if abs(target - self._width_raw) >= LANE_WIDTH_HYST:
      self._width_raw = _clamp_width_raw(target)

  def _slew(self, offsets):
    """Rate-limit the displayed offsets toward the new fit (SLEW_MAX_STEP per update) so the dash
    lane can't jump when the model's prediction jumps. An all-sentinel fit (path short of D_MAX)
    draws nothing, so pass it through and reset; likewise start at the fit when nothing was drawn
    (no visible jump either way)."""
    if offsets[0] == OFFSET_UNAVAILABLE:
      self._displayed = None
      return offsets
    target = np.asarray(offsets, dtype=float)
    if self._displayed is None:
      self._displayed = target
    else:
      self._displayed = self._displayed + np.clip(target - self._displayed, -SLEW_MAX_STEP, SLEW_MAX_STEP)
    return [int(v) for v in np.round(self._displayed)]

  def update(self, model, v_ego, lead_d, canfd: bool = False, steer_deg: float = 0.0) -> DashLane:
    """`model` = modelV2 (None when invalid); `v_ego` m/s; `lead_d` lead distance m (0 = none); `steer_deg` steering-wheel
    angle (radarless: straightens the drawn lane in tight turns, see DASH_TURN_FLAT_ANGLE_LO). Returns a DashLane.
    Returns blank when the model is missing/invalid, no ego line is confident, or the reach rounds to zero.
    Reach is the drawn length based on speed and lead distance. We don't show full reach as at low speeds because
    the model's lane lines tend to be less accurate/confident on busy non-highway streets."""
    x = y = None
    left_on = right_on = False
    width = None
    if model is not None:
      x, y, left_on, right_on, width = select_lane_render(model, self._left_on, self._right_on, self._width)
    if x is None:
      self._displayed = None
      return self._blank()
    self._left_on, self._right_on = left_on, right_on
    self._update_width(width)

    reach = float(np.clip(max(v_ego / DASH_PATH_FULL_LEN_SPEED, lead_d / DASH_PATH_LEAD_FULL_DIST, DASH_PATH_MIN_REACH), 0.0, 1.0))
    if round(reach * LANE_LENGTH_MAX_VALUE) <= 0:
      self._displayed = None
      return self._blank()
    if not canfd:  # measured against the radarless camera only; CAN FD keeps the stock radar's law as fitted
      y = straighten_in_turn(x, y, steer_deg)
    return DashLane(self._slew(encode_lane_path(x, y, canfd)), reach, left_on, right_on, v_ego=v_ego,
                    lane_width=self._width, lane_width_raw=self._width_raw)

  def _blank(self) -> DashLane:
    return DashLane([OFFSET_UNAVAILABLE] * NUM_PTS, 0.0, False, False, lane_width=self._width, lane_width_raw=self._width_raw)
