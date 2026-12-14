import math
import unittest
from types import SimpleNamespace

import numpy as np

from opendbc.can import CANPacker
from opendbc.can.dbc import DBC
from opendbc.car.honda import lane_path


def model_at(center_y, width=3.3, left_prob=1.0, right_prob=1.0):
  """Fake modelV2 with the lane center at center_y (m, +right as in modelV2: the left line has the smaller y)."""
  x = list(np.linspace(0.0, 110.0, 23))

  def line(y):
    return SimpleNamespace(x=x, y=[y] * len(x))
  h = width / 2.0
  return SimpleNamespace(laneLines=[line(center_y - 3 * h), line(center_y - h), line(center_y + h), line(center_y + 3 * h)],
                         laneLineProbs=[0.0, left_prob, right_prob, 0.0])


V_EGO = 30.0


class TestLanePathSlew(unittest.TestCase):
  def test_first_fit_shown_unslewed(self):
    # nothing on the dash yet: start at the fit, no ramp-in from center
    fitter = lane_path.LanePathFitter()
    dl = fitter.update(model_at(-2.0), V_EGO, 0.0)
    assert dl.offsets == lane_path.encode_lane_path(*_lane_xy(-2.0))

  def test_step_is_rate_limited(self):
    fitter = lane_path.LanePathFitter()
    prev = fitter.update(model_at(0.0), V_EGO, 0.0).offsets
    assert all(o == 0 for o in prev)

    target = lane_path.encode_lane_path(*_lane_xy(-2.0))
    max_step = math.ceil(lane_path.SLEW_MAX_STEP)
    for _ in range(10):
      cur = fitter.update(model_at(-2.0), V_EGO, 0.0).offsets
      for p, c, t in zip(prev, cur, target, strict=True):
        assert abs(c - p) <= max_step
        assert abs(t - c) <= abs(t - p)  # monotonic approach
      prev = cur
    assert prev == target  # |target| ~ 60 raw: converged well within 10 updates

  def test_full_scale_takes_two_seconds(self):
    # center -> full-scale (max turn) must take SLEW_FULL_SCALE_SECONDS at the 50 Hz update rate
    fitter = lane_path.LanePathFitter()
    fitter.update(model_at(0.0), V_EGO, 0.0)
    # CAN FD gain saturates at realistic laterals; radarless gain does not at -100 m
    target = lane_path.encode_lane_path(*_lane_xy(-100.0), canfd=True)
    assert all(t == lane_path.OFFSET_VALID_MAX for t in target)

    n_updates = round(lane_path.SLEW_FULL_SCALE_SECONDS * lane_path.SLEW_UPDATE_RATE_HZ)
    for i in range(n_updates):
      dl = fitter.update(model_at(-100.0), V_EGO, 0.0, canfd=True)
      if i < n_updates - 1:
        assert dl.offsets != target
    assert dl.offsets == target

  def test_blank_resets_slew(self):
    # once the lane blanks off the dash, the next fit is shown directly (no slew across the gap)
    fitter = lane_path.LanePathFitter()
    fitter.update(model_at(0.0), V_EGO, 0.0)
    dl = fitter.update(None, V_EGO, 0.0)
    assert dl.offsets == [lane_path.OFFSET_UNAVAILABLE] * lane_path.NUM_PTS
    dl = fitter.update(model_at(-2.0), V_EGO, 0.0)
    assert dl.offsets == lane_path.encode_lane_path(*_lane_xy(-2.0))

  def test_short_path_passthrough_and_reset(self):
    # a fit that doesn't reach D_MAX encodes all-sentinel: pass it through and reset the slew state
    fitter = lane_path.LanePathFitter()
    fitter.update(model_at(0.0), V_EGO, 0.0)

    short = model_at(-2.0)
    for ll in short.laneLines:
      ll.x = ll.x[:10]  # max ~50 m < D_MAX
      ll.y = ll.y[:10]
    dl = fitter.update(short, V_EGO, 0.0)
    assert dl.offsets == [lane_path.OFFSET_UNAVAILABLE] * lane_path.NUM_PTS

    dl = fitter.update(model_at(-2.0), V_EGO, 0.0)
    assert dl.offsets == lane_path.encode_lane_path(*_lane_xy(-2.0))


def _lane_xy(center_y):
  m = model_at(center_y)
  return m.laneLines[1].x, [(a + b) / 2.0 for a, b in zip(m.laneLines[1].y, m.laneLines[2].y, strict=True)]


class TestLanePathGain(unittest.TestCase):
  def test_canfd_gain_is_higher_than_radarless(self):
    x, y = _lane_xy(-2.0)
    radarless = lane_path.encode_lane_path(x, y, canfd=False)
    canfd = lane_path.encode_lane_path(x, y, canfd=True)
    assert radarless != canfd
    assert all(abs(c) >= abs(r) for c, r in zip(canfd, radarless, strict=True))

  def test_radarless_far_boost_ramps_in(self):
    # original law up to RADARLESS_BOOST_D0, +RADARLESS_FAR_BOOST from RADARLESS_BOOST_D1 on, monotonic between
    d = lane_path.LOOKAHEAD
    ratio = lane_path.GAIN_RADARLESS / (6.27 + 0.0106 * d + 0.000354 * d ** 2)
    assert np.allclose(ratio[d <= lane_path.RADARLESS_BOOST_D0], 1.0)
    assert np.allclose(ratio[d >= lane_path.RADARLESS_BOOST_D1], 1.0 + lane_path.RADARLESS_FAR_BOOST)
    assert np.all(np.diff(ratio) >= 0)
    mid = (lane_path.RADARLESS_BOOST_D0 + lane_path.RADARLESS_BOOST_D1) / 2
    assert math.isclose(float(lane_path.radarless_boost(mid)), 1.0 + lane_path.RADARLESS_FAR_BOOST / 2)

  def test_radarless_fitter_uses_radarless_gain(self):
    fitter = lane_path.LanePathFitter()
    dl = fitter.update(model_at(-2.0), V_EGO, 0.0, canfd=False)
    assert dl.offsets == lane_path.encode_lane_path(*_lane_xy(-2.0), canfd=False)

  def test_canfd_fitter_uses_canfd_gain(self):
    fitter = lane_path.LanePathFitter()
    dl = fitter.update(model_at(-2.0), V_EGO, 0.0, canfd=True)
    assert dl.offsets == lane_path.encode_lane_path(*_lane_xy(-2.0), canfd=True)


def curved_model(center_y0, k, width=3.3):
  """Fake modelV2 whose lane center bends: y = center_y0 + k * x**2 (m, +right)."""
  m = model_at(0.0, width=width)
  for ll in m.laneLines:
    ll.y = [y + center_y0 + k * xi ** 2 for xi, y in zip(ll.x, ll.y, strict=True)]
  return m


def _center_m(offsets):
  """Radarless raw offsets -> lane-center lateral (m, +right as in modelV2)."""
  return -np.asarray(offsets, dtype=float) / lane_path.GAIN_RADARLESS


class TestTurnStraightening(unittest.TestCase):
  def test_bend_scale_ramp(self):
    lo, hi = lane_path.DASH_TURN_FLAT_ANGLE_LO, lane_path.DASH_TURN_FLAT_ANGLE_HI
    for a in (0.0, lo, -lo):
      assert lane_path.turn_bend_scale(a) == 1.0
    for a in (hi, -hi, 400.0, -400.0):
      assert lane_path.turn_bend_scale(a) == 0.0
    mid = (lo + hi) / 2
    assert math.isclose(lane_path.turn_bend_scale(mid), 0.5)
    assert lane_path.turn_bend_scale(mid) == lane_path.turn_bend_scale(-mid)
    angles = np.linspace(0.0, 2 * hi, 50)
    assert np.all(np.diff([lane_path.turn_bend_scale(a) for a in angles]) <= 0)

  def test_small_angle_leaves_path_unchanged(self):
    m = curved_model(0.3, 0.002)
    straight = lane_path.LanePathFitter().update(m, 8.0, 0.0, steer_deg=0.0)
    at_lo = lane_path.LanePathFitter().update(m, 8.0, 0.0, steer_deg=-lane_path.DASH_TURN_FLAT_ANGLE_LO)
    assert at_lo.offsets == straight.offsets
    x, y = m.laneLines[1].x, [(a + b) / 2 for a, b in zip(m.laneLines[1].y, m.laneLines[2].y, strict=True)]
    assert straight.offsets == lane_path.encode_lane_path(x, y)

  def test_tight_turn_draws_straight_from_near_offset(self):
    # right turn (wheel negative), lane bending right, car 0.3 m left of center: drawn flat at the 2 m offset
    m = curved_model(0.3, 0.004)
    dl = lane_path.LanePathFitter().update(m, 5.0, 0.0, steer_deg=-lane_path.DASH_TURN_FLAT_ANGLE_HI)
    near = 0.3 + 0.004 * lane_path.D_NEAR ** 2
    assert np.allclose(_center_m(dl.offsets), near, atol=0.6 / lane_path.GAIN_RADARLESS.min())

  def test_partial_turn_scales_bend(self):
    m = curved_model(-0.2, -0.003)  # left turn, car right of center
    lo, hi = lane_path.DASH_TURN_FLAT_ANGLE_LO, lane_path.DASH_TURN_FLAT_ANGLE_HI
    full = _center_m(lane_path.LanePathFitter().update(m, 6.0, 0.0, steer_deg=0.0).offsets)
    half = _center_m(lane_path.LanePathFitter().update(m, 6.0, 0.0, steer_deg=(lo + hi) / 2).offsets)
    y0 = -0.2 - 0.003 * lane_path.D_NEAR ** 2
    tol = 1.0 / lane_path.GAIN_RADARLESS.min()  # one raw count
    assert np.allclose(half - y0, 0.5 * (full - y0), atol=tol)

  def test_drift_onto_line_still_shown(self):
    # the 2 m offset (where the car sits in the lane) is never straightened away
    m = curved_model(-1.6, 0.004)  # car 1.6 m right of center, i.e. on the right line
    dl = lane_path.LanePathFitter().update(m, 5.0, 0.0, steer_deg=-200.0)
    assert math.isclose(_center_m(dl.offsets)[0], -1.6 + 0.004 * lane_path.D_NEAR ** 2, abs_tol=0.1)

  def test_canfd_not_straightened(self):
    m = curved_model(0.3, 0.004)
    a = lane_path.LanePathFitter().update(m, 5.0, 0.0, canfd=True, steer_deg=0.0)
    b = lane_path.LanePathFitter().update(m, 5.0, 0.0, canfd=True, steer_deg=-200.0)
    assert a.offsets == b.offsets


def _lkas_hud_2_width(msg):
  """Decode LANE_WIDTH from a packed LKAS_HUD_2 (addr, dat, bus)."""
  dbc = DBC("honda_bosch_radarless_generated")
  m = next(m for m in dbc.msgs.values() if m.name == "LKAS_HUD_2")
  return m.sigs["LANE_WIDTH"].get_raw_value(msg[1])


class TestLaneWidth(unittest.TestCase):
  def test_width_converges_to_measured(self):
    fitter = lane_path.LanePathFitter()
    dl = fitter.update(model_at(0.0, width=3.7), V_EGO, 0.0)
    # one update moves 1/(tau * rate) of the way from the default
    alpha = 1.0 / (lane_path.LANE_WIDTH_TAU * lane_path.SLEW_UPDATE_RATE_HZ)
    assert math.isclose(dl.lane_width, lane_path.LANE_WIDTH_M_DEFAULT + alpha * (3.7 - lane_path.LANE_WIDTH_M_DEFAULT))
    for _ in range(round(5 * lane_path.LANE_WIDTH_TAU * lane_path.SLEW_UPDATE_RATE_HZ)):
      dl = fitter.update(model_at(0.0, width=3.7), V_EGO, 0.0)
    assert abs(dl.lane_width - 3.7) < 0.01  # ~e^-5 of the step left after 5 time constants
    # sent counts: what the stock camera would send for this lane, to within the hysteresis band
    target = (dl.lane_width + lane_path.LANE_WIDTH_CAMERA_OFFSET) / lane_path.LANE_WIDTH_SCALE
    assert abs(dl.lane_width_raw - target) < lane_path.LANE_WIDTH_HYST

  def test_implausible_width_ignored(self):
    fitter = lane_path.LanePathFitter()
    for w in (lane_path.LANE_WIDTH_M_MIN - 0.1, lane_path.LANE_WIDTH_M_MAX + 0.1):
      dl = fitter.update(model_at(0.0, width=w), V_EGO, 0.0)
      assert dl.lane_width == lane_path.LANE_WIDTH_M_DEFAULT

  def test_low_confidence_width_ignored(self):
    # both lines drawn, but one is below LANE_WIDTH_MIN_PROB: draw them, don't learn the width from that frame
    fitter = lane_path.LanePathFitter()
    p = (lane_path.LANE_WIDTH_MIN_PROB + lane_path.DASH_PATH_PROB_ON) / 2
    dl = fitter.update(model_at(0.0, width=3.9, left_prob=p), V_EGO, 0.0)
    assert dl.left_line and dl.right_line
    assert dl.lane_width == lane_path.LANE_WIDTH_M_DEFAULT
    dl = fitter.update(model_at(0.0, width=3.9), V_EGO, 0.0)
    assert dl.lane_width > lane_path.LANE_WIDTH_M_DEFAULT

  def test_one_line_uses_held_measured_width(self):
    fitter = lane_path.LanePathFitter()
    fitter._width = 3.8  # as if converged on a wide lane
    # only the right line is trusted: the center sits half the held width left of it, and the width is held
    m = model_at(0.5, width=3.8, left_prob=0.0)
    dl = fitter.update(m, V_EGO, 0.0)
    assert dl.lane_width == 3.8
    assert not dl.left_line and dl.right_line
    x, yr = m.laneLines[2].x, m.laneLines[2].y
    assert dl.offsets == lane_path.encode_lane_path(x, [y - 1.9 for y in yr])
    assert dl.offsets == lane_path.encode_lane_path(*_lane_xy(0.5))

  def test_width_held_while_blank(self):
    fitter = lane_path.LanePathFitter()
    fitter._width = 3.6
    assert fitter.update(None, V_EGO, 0.0).lane_width == 3.6

  def test_lane_width_raw_scale_offset_and_clamp(self):
    # 0.1 m/count, camera reads LANE_WIDTH_CAMERA_OFFSET narrower than the model: a 3.56 m model lane -> 33,
    # the median the stock camera sent for a median 3.56 m model width on the daytime highway drive
    assert lane_path.lane_width_raw(3.56) == 33
    assert lane_path.lane_width_raw(3.3) == 30
    assert lane_path.lane_width_raw(1.0) == lane_path.LANE_WIDTH_RAW_MIN
    assert lane_path.lane_width_raw(9.0) == lane_path.LANE_WIDTH_RAW_MAX

  def test_sent_width_has_hysteresis(self):
    fitter = lane_path.LanePathFitter()
    scale, off = lane_path.LANE_WIDTH_SCALE, lane_path.LANE_WIDTH_CAMERA_OFFSET

    def at(raw_target):  # set the smoothed width so the camera-equivalent target is raw_target counts
      fitter._width = raw_target * scale - off
      fitter._update_width(None)
      return fitter._width_raw

    fitter._width_raw = 33
    assert at(33.7) == 33   # past x.5 but inside the hysteresis band: no flicker
    assert at(33.8) == 34   # moved a full band: step
    assert at(33.3) == 34   # back below x.5, still inside the band: hold
    assert at(33.2) == 33

  def test_lkas_hud_2_sends_width_only_when_shown(self):
    packer = CANPacker("honda_bosch_radarless_generated")
    shown = lane_path.create_lkas_hud_2(packer, 0, 0, reach=1.0, lane_width_raw=35)
    hidden = lane_path.create_lkas_hud_2(packer, 0, 0, reach=0.0, lane_width_raw=35)
    clamped = lane_path.create_lkas_hud_2(packer, 0, 0, reach=1.0, lane_width_raw=99)
    assert _lkas_hud_2_width(shown) == 35
    assert _lkas_hud_2_width(hidden) == 0
    assert _lkas_hud_2_width(clamped) == lane_path.LANE_WIDTH_RAW_MAX


if __name__ == "__main__":
  unittest.main()
