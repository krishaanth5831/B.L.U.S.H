"""The sim scene's pieces: mini greenhouse + SO-101 with fin-ray fingers (cut-and-hold tips) + cameras.

    m, d = compose(static_xml, tomato_xml, equality_xml, arm=True, cut_hold=True, crate=(centre, size))
    s = arm_spec(cut_hold=True)       the arm alone (MjSpec), as compose attaches it at ARM_BASE / ARM_YAW_DEG

truss_scene.py builds the harvest scenes (vines, trusses, crate, ripeness) from these. Layout comes from
hardware/greenhouse/lasercut/greenhouse_lasercut.py (mm there, metres here): 3 vine rows at y = +0.4 / 0 / -0.4,
end frames at x = 0 and 0.74, crop rails at z = 0.52, arm shoulder at x = 0.37 mid-aisle. Cameras: "birdseye" on
its mast behind row R0, "base" low off the arm's base (always in the model; its bracket only in rig "base" scenes),
"arm/claw" on the wrist.

⚠️ The arm model needs the SO-ARM100 files: run ./fetch_so101.sh once (sim/assets/so101 is gitignored).
"""
import json
import os
import pathlib

import mujoco
import numpy as np

from cameras import pinhole_size
from lens import LENSES

HERE = pathlib.Path(__file__).resolve().parent
SO101_XML = HERE / "assets" / "so101" / "so101_new_calib_camera.xml"
FINRAY = HERE / "assets" / "finray"

TIMESTEP = 0.002                # 500 Hz (same as the Vinea FR5 sim); camera frames are taken every 15th step = 30 fps
# ⚠️ Grasping needs elliptic friction cones + impratio > 1. With MuJoCo's default pyramidal cones a
# squeezed 10 g fruit crept out of the fingers at 0.1 N of tangential load under 8 N of grip
# (the single-fruit grasp test, removed 2026-11-08). MuJoCo's docs recommend exactly this for grasping.
CONE, IMPRATIO = "elliptic", 10
CAM_W, CAM_H = 640, 480         # config/hardware.env: what the gate and the policy are trained on

# --- greenhouse (greenhouse_lasercut.py) ---
T = 0.006                        # ply thickness
HOUSE_L = 0.740                  # inner length between end frames
ROWS = (0.400, 0.0, -0.400)
POST_W = 0.060
BAND = (0.500, 0.590)            # crop tie band in the end frames
CROP_Z = 0.520                   # underside of the crop flange = where the vines hang from
WEB_H, ANCHOR_WEB_H, FLANGE_W = 0.050, 0.030, 0.050
BASE_H, EAR = 0.030, 0.040
ROOF_DEG = 15.0
KEYHOLE_OFF = 0.015              # vines hang from keyholes 15 mm off the row line
PLY_RGBA = "0.82 0.70 0.52 1"    # birch ply, guess (unverified; Tier 1 swaps in a photo texture)

# --- arm ---
# Shoulder at (370, +-200, 117) mm in the generator. The base sits on the table at (0.37, 0.2, 0);
# the 117 mm is the URDF shoulder_lift height above the base (checked: upper_arm body at z 0.117).
ARM_BASE = (0.370, 0.200, 0.0)
# K7 (2026-10-20): the base faces the vine row, i.e. turned 90 deg left from facing down the aisle
# (+x, away from the mast), so shoulder_pan 0 points at R1 (+y). Facing down the aisle the arm
# reached a third of the tomatoes (sampled IK, seed 3); facing the row, every ripe one (3 mm IK check).
ARM_YAW_DEG = 90.0
TARGET_ROW = 0.400               # R1, the row the base faces (K7, 2026-10-20). The aisle at y = 0.2 serves rows
                                 # 0.4 and 0.
SHOULDER_IN_BASE = np.array([0.069, -0.018, 0.117])   # upper_arm body origin at q = 0 (MJCF, checked)
REACH_M = 0.30                   # within this of the shoulder: the reach mask (truss_target.reach_mask) (guess; the
                                 # generator's 0.40 is full stretch to the jaw tip)
# Where every scene starts, until the first leader command snaps the sim arm to the leader's pose
# (and where rollouts start). Normalised units: arm tucked low, turned to the robot's LEFT (toward the
# mast end; pan -90 turns that way on this arm). >= 19 mm from every fruit, post, rail and the crate
# in 30 layouts, and no ripe fruit hidden from the birdseye (2026-10-20). ⚠️ Not:
# - the joint zero: the arm straight out reaches into the vines now that the base faces the row
# - the old folded pose: it leans back into row 0's floor rail
# - the same pose turned right: the hand lands in the crate or on the table
# - elbow 100 (fully folded): the lower arm presses into the shoulder and the servo can't hold it
START_NORM = (-90.0, -40.0, 90.0, -40.0, 0.0, 50.0)
# lerobot so_follower configure(): gripper Max_Torque_Limit 500 = 50 % of max. MJCF max is 3.35 N.m.
# ⚠️ The servo also drops to Overload_Torque 25 % once it's stalled long enough (squeezing a
# fruit or stalk). The sim doesn't model that drop (the single-fruit grasp check tested 25 % separately).
GRIPPER_TORQUE = 0.5 * 3.35
# follower_white gripper range 2030..3481 ticks = 127.5 deg of travel from the -10 deg closed stop,
# so the real jaw opens to 117.5 deg. The MJCF limit of 100 deg would clip the top 14 %.
GRIPPER_RANGE_RAD = (np.radians(-10.0), np.radians(-10.0 + (3481 - 2030) * 360 / 4095))
# --- fin-ray fingers that bend (K7, 2026-10-20: the rigid ones didn't wrap the fruit, and it slipped out) ---
# Each TPU finger is the real fin-ray mechanism: front flank, back flank and ribs as thin plates
# joined at flexible hinges where the ribs meet the flanks, the flanks rooted in the clamped block
# and joined in the solid tip cap (geometry from the print: build_finray_meshes.py -> chain.json
# "ladder"). The ribs close each cell into a loop (connect constraints), so pushing the front flank
# in at mid-length curls the tip TOWARD the object: the fin-ray effect that wraps the fruit.
# ⚠️ A plain chain of hinges along the front flank was tried first: it bends away from the fruit,
# opens the gap toward the tip, and the fruit crept 6 mm out toward the tip while shaking (grasp check, 2026-10-20).
# ⚠️ unverified: the printed finger's stiffness, as force per mm of dent when pushed at mid-length.
# Measure it: push the middle of a printed finger with the kitchen scale and read the force at 5 mm.
# The hinge springs are scaled to it (finray_stiffness). 2 N/mm = a soft TPU 95A fin ray, guess.
FINRAY_K_MID_N_PER_MM = 2.0
FINRAY_RANGE_DEG = 35.0          # per hinge; a cell folds about this far before its plates meet
FINRAY_OMEGA_MAX = 250.0         # rad/s: armature keeps each hinge this slow, stable at the 2 ms step
FINRAY_DAMPING_RATIO = 0.7
# The flanks enter the solid block (and the solid tip cap) as built-in ends: a beam fixed at one end
# is about twice as stiff there as at a free joint (pseudo-rigid-body rule of thumb), so those hinges
# get this factor on the flank stiffness.
FINRAY_BUILT_IN_FACTOR = 2.0
# The rib-to-back-flank pins: near-hard (impedance 0.99-0.999), so the cells don't stretch. With
# MuJoCo's default softness they stretched by a third of the dent (0.28 mm at 2 N), i.e. the
# ribs barely held the back flank.
FINRAY_LOOP_SOLREF = (0.004, 1.0)
FINRAY_LOOP_SOLIMP = (0.99, 0.999, 0.0001, 0.5, 2)
# Collision bits: a finger's own plates never collide with each other (they overlap at every
# hinge), but the two fingers do collide with each other, and with everything else (contype 1).
FIXED_FINGER_BITS, MOVING_FINGER_BITS = (2, 1 | 4), (4, 1 | 2)   # (contype, conaffinity)
# TPU on tomato skin. ⚠️ unverified (guess): sliding friction 1.2 (raised from 1.0 when K7 saw fruit
# slip, 2026-10-20), torsional 0.02 m, rolling 0.0001 m (tiny on purpose: big rolling friction makes
# spheres stick in a way real fruit doesn't). condim 6 = sliding + twisting + rolling resistance.
FINGER_FRICTION = (1.2, 0.02, 0.0001)
FINGER_CONDIM = 6
# The finger geoms set the contact (priority over the fruit). ⚠️ MuJoCo's default softness scales
# with the 10 g fruit's mass, which let the fruit sink up to 13 mm into rigid fingers (grasp check,
# 2026-10-20) and made the hold mushy. The bending now comes from the hinges, so contacts are stiff.
FINGER_SOLREF = (0.004, 1.0)     # timeconst = 2 x the 2 ms step, MuJoCo's stability floor
FINGER_SOLIMP = (0.95, 0.99, 0.001, 0.5, 2)
FINGER_PRIORITY = 1
# The stubs carry no collision (their hull would fill the jaw opening), so a box stands in for the
# bottom of the stock gripper body between the fingers: z -37.2 mm is where the body ends and the
# fixed finger starts (finray_gripper.py FINGERS["fixed"] z_cut, measured). Without it a squeezed fruit
# slides back through the palm and is lost (the single-fruit scene check caught it). x/y extent = between the finger
# flanks at their base, guess (unverified).
PALM_BOX_MM = ((-13.0, -10.0, -40.0), (8.0, 10.0, -37.0))
# --- cut-and-hold fingertips (truss harvesting, K7 2026-11-03: "blade on the fingertips") ---
# ⚠️ Design guesses until K7 picks and mounts real parts. Closed empty, the finger tips stay ~3 mm apart at
# the -10 deg stop and 16 mm at 0 deg (probe, 2026-11-03): a 3-5 mm stalk slips through bare fingers. So each
# tip cap carries a rigid insert: a blade on its stem-side face (gripper -y), and a spring-loaded clamp pad on
# the rest of its width. The pads stand proud of the blades, so they touch the stalk first; the blades bypass
# each other like secateurs (they don't collide with each other) and cut where the stalk leaves the stem side;
# the pads keep the truss side squeezed after the cut. Sizes below are in the tip cap's own frame (x across
# the jaw, y = gripper y, z along the finger, tip at -z).
# ⚠️ Rigid fingers. On the soft TPU fin-ray tips (2 N/mm) the inserts didn't cut: the finger curls around the
# stalk (the fin-ray effect), twisting the blades ~30 deg off it, and the stalk slid out (blade edge 5.5-12 mm
# out: 4-20 N peaks, never held 50 ms; check_truss_cut.py renders, 2026-11-03). The same finger shape 20x
# stiffer cut 3-5 mm stalks in 0.45 s and held them through the shake. K7 (2026-11-03): print the fingers
# in PLA for truss harvesting. The sim keeps the fin-ray ladder with near-rigid hinges for that.
RIGID_FINGER_K_N_PER_MM = 40.0
# Blade edge past the cap face: 4 mm squeezed a 3-5 mm stalk with 25-29 N against a 6.4-10.7 N cut force on
# the rigid fingers (check_truss_cut.py, 2026-11-03); 6 mm cut too, with no gain.
BLADE_PROTRUDE = 0.004
# Bypass: side by side in y, stem side. Each blade is 2 mm thick in y (SHEAR scene.BLADE_T_COL: a thinner box
# tunnels at 2 ms).
BLADE_Y = {"fixed": (-0.009, -0.007), "moving": (-0.007, -0.005)}
# Blade + pad extent along the finger (cap is -2..+2 mm). ⚠️ The closing tips aren't parallel, and an 8 mm
# tall insert (-6..+2) let the squeezed stalk ride out over its palm end (3 mm stalk) or past its tip end
# (5 mm) before the cut (check_truss_cut.py, 2026-11-03). Taller, with lips at both ends (PAD_LIP), it can't.
TIP_Z = (-0.008, 0.008)
PAD_LIP = (0.0015, 0.0015)       # lip height past the pad face, lip length along the finger: a channel
PAD_Y = (-0.0045, 0.009)         # pad across the rest of the finger width (18 mm)
PAD_T = 0.003                    # pad thickness
PAD_PROUD = 0.001                # pad face this much past the blade edge at rest (touches the stalk first)
PAD_K = 1000.0                   # N/m: ~6 N squeeze on a 4 mm stalk at the -10 deg stop (guess, unverified)
PAD_PRELOAD = 0.001              # m: the spring rests this far past the pad's stop (1 N preload)
PAD_ARMATURE = 0.01              # kg: keeps the 1000 N/m slide stable at the 2 ms step (design choice)
# Rubber on stalk, guess (unverified). Torsional 0.002 m = the contact patch's radius on a 3-5 mm stalk:
# ⚠️ at 0.02 the pads held a 6-8 fruit truss stiffly sticking out 10-17 cm from the jaw (its weight's
# ~0.07 N.m stayed under 0.02 m x 6 N), so it never hung down and hardly fit any crate (2026-11-03). Real pads
# on a round stalk let it swing down to hang below the grip, as a truss does in cut-and-hold shears.
PAD_FRICTION = (1.5, 0.002, 0.0001)
BLADE_BITS = (8, 1)              # touches the stalk, fruit and scenery (contype 1); not the fingers or the other blade
PAD_BITS = (16, 1)               # same, and not the other pad
STEEL_RGBA, PAD_RGBA = (0.78, 0.80, 0.84, 1), (0.85, 0.45, 0.15, 1)
# ⚠️ Stiff blade contacts. With the finger contacts' solimp (0.95-0.99 over 1 mm) the blades sank 5 mm into a
# stalk held by the stiffened cut weld and the jaw reached its -10 deg stop with 7-8.5 N on the blades instead of
# stalling on the stalk (check_truss_cut.py, 2026-11-03; 25-29 N while the truss still swung on a soft knuckle).
BLADE_SOLIMP = (0.99, 0.999, 0.0002, 0.5, 2)
PLA_RGBA = (0.92, 0.92, 0.90, 1)   # ⚠️ unverified: real filament colours. The claw camera sees these.
TPU_RGBA = (0.15, 0.15, 0.15, 1)

# --- cameras ---
# Birdseye (K7 2026-10-28, same setup as S.H.E.A.R sim/layout.py): on a mast behind the empty row R0,
# level, looking straight at the vine row R1 through the gap between R0's crop rail and anchor rail.
# Centred on the row, ~0.55 m from it: the 72 x 52 deg frame (lens.py) covers ~0.8 m of row and z ~0.08-0.60.
# It no longer looks over the arm's shoulder down the aisle (the old pose: (-0.120, 0.200, 0.423), 20 deg down,
# from the printed-mast design). Design pose, unverified until the new mast stands in the greenhouse.
BIRDSEYE_POS = (0.370, -0.150, 0.340)
BIRDSEYE_TILT_DEG = 0.0          # + = looking down
# The mast (S.H.E.A.R layout.py, design guesses): base plate, pole behind the lens, bracket, camera housing.
# ⚠️ The housing starts MAST_LENS_GAP behind the lens point: randomize.py moves the camera up to +-1 cm, and
# a camera inside its own housing renders black.
MAST_POLE_R, MAST_BACK, MAST_LENS_GAP = 0.012, 0.055, 0.012
MAST_BASE_XYT = (0.11, 0.11, 0.008)
CAM_BOARD = (0.032, 0.032, 0.020)   # InnoMaker 32 x 32 mm board in its housing: width, height, depth
LENS_R, LENS_LEN = 0.008, 0.012
# Lens: every camera renders a wider pinhole image that lens.py bends into the 640x480 frame
# (⚠️ guessed from the InnoMaker spec until calibrated; sim/cameras.json overrides it).
# Base camera (rig "base", K7 2026-11-06): the birdseye module moved onto a bracket off the arm's base plate, low and
# to the robot's left, looking up and across at the truss band. Picked by a probe of 7 spots over 11 plannable scenes
# (2026-11-06): at the cut it saw the target stalk AND the blades in 8 of 11 (the birdseye: 0 of 11, the arm hides
# them); at the start frame the target truss shows and the folded arm takes ~15 % of the frame; the arm came within
# 3 cm of the lens in 2 of 11 episodes (bounding spheres, so an overestimate) and no fruit closer than 28 mm. Closer
# in failed: 16 cm left, 2 cm back had the folded start-pose arm filling 58 % of the frame (it rests on the robot's
# left), and spots under the truss band had a tomato a few cm from the lens. Offset from ARM_BASE in world axes: x
# along the aisle (- = the robot's left), y toward the row. Design pose, unverified until the bracket is printed.
BASE_CAM_OFFSET = (-0.28, 0.06, 0.10)
BASE_CAM_AIM = (0.34, 0.37, 0.22)   # middle of the truss band's cut points (truss_scene STEM_X, KNUCKLE_Z)
BASE_POST_R = 0.008                  # bracket post from the table to the camera housing (printed, guess)
# Cart cameras (rig "trio": two fixed cameras + the claw, K7 2026-11-26 "3 cameras instead of 2 but also placed in a
# more calculated location and position"). name: (offset from ARM_BASE, aim in world coordinates), as the base camera.
# The pick (2026-11-26, own_sim_measurements.md section 24): both on ONE upright at the cart's far left on the row
# side, 35 cm to the left of the arm base and 10 cm toward the row. From whatif/camera_score.py on dataset v5's own
# 734 cut scenes (world crate23, old start) and whatif/camera_sweep_logs.py on its 800 recorded episodes:
#   - every spot nearer the arm was in the way in the recorded episodes: the best-scoring one (on the deck by the
#     crate) had the arm within 4 cm in 561 of 800 episodes and through it. At this upright, over every frame of all
#     800 episodes, the arm never came under 4 cm of the line under the lens (nearest 4.4 cm). A carried truss came
#     as near as 1.7 cm to that line (under 4 cm in 10 of the 735 cut episodes, every 3rd frame); the post itself
#     stands about 1.8 cm behind the lens, further from both. With the real post and housings in the model nothing
#     touches them in any of the 32 episodes that came within 6 cm (section 26; today's base bracket: a carried
#     truss under 4 cm in 85 episodes, the arm in 314).
#   - "high" (lens 42 cm above the deck top; first in the rig, so the cue numbers are its): sees the cut point at
#     the start in 98 % of the scenes (the base camera: 79 %), the stalk and a blade just before the cut in 98 %
#     (57 %), and has the cut point inside the picture in all 734.
#   - "low" (5 cm): 85 % and 56 %, inside the picture in all 734. Together: one of the two sees stalk and blade just
#     before the cut in 99 % and at the cut in 95 %; their lines of sight cross at 61 deg (median).
# Aims: per camera the best of the scorer's aim grid (on the stems' line y 0.37).
# ⚠️ At x 0.02 the post and the housings' backs reach 3-6 mm into the simulated house's end frame (ply at x <= 0:
#   the base tie below 3 cm). Static on static and behind both lenses, so nothing collides or shows. 0.02 is the
#   position that was scored and swept; 1 cm further in would leave the arm under 4 cm.
# ⚠️ With both on one upright, "high"'s post runs through "low"'s housing, 1-2 cm behind its lens: one post in real
#   life too. Neither bracket shows in the other's picture (checked on the re-make's first pictures, section 26).
# ⚠️ Real cart: an upright on an outrigger batten that reaches 21 cm past the deck's left end (the deck ends 14 cm
#   from the arm base). On the plank rig (hardware/greenhouse/pipe_rail_rig/README.md) the end frames stand 375 mm
#   from the arm since K7 chose the longer house (2026-11-28), so the post stands just inside the end frame, as
#   here; with v3's 225 mm it stood 12.5 cm OUTSIDE it. Arm B's post is this one turned HALF A TURN about
#   the middle of the house, not a mirror image (the arms face opposite rows; a mirrored post would stand on arm
#   B's right and flip its pictures). Worked out and drawn in hardware/greenhouse/pipe_rail_rig/
#   cart_camera_post.py (2026-11-27). Nothing built, nothing checked on hardware.
# ⚠️ Height of "high": 0.42 (K7 2026-11-26, shown 0.34 beside it: "stick with 42"). It stands above the truss band
#   (cut points 0.13-0.31 m), where a real crop has leaves (the plank rig has none). At 0.34 on the same post the
#   pair still sees stalk and blade before the cut in 95 % (99 % here) and at the cut in 91 % (95 %). Moving the
#   lens down the post later is a re-render from the state logs (remake_pictures.py), not a re-recording.
CART_CAMS = {
    "high": ((-0.35, 0.10, 0.42), (0.30, 0.37, 0.22)),
    "low": ((-0.35, 0.10, 0.05), (0.34, 0.37, 0.26)),
}
BIRDSEYE_FOVY = LENSES["birdseye"].fovy
CLAW_FOVY = LENSES["claw"].fovy
OFF_W, OFF_H = pinhole_size()    # offscreen buffer must fit the pinhole renders, not just 640x480
# Claw mount: SO-ARM100's stock wrist camera mount (32x32 UVC module) from
# so101_new_calib_camera.xml. The user's claw camera sits on that stock mount, unchanged (2026-10-20),
# and the InnoMaker board is 32x32 too. Its body +z points at the grasp zone (checked, dot 0.97), and
# a MuJoCo camera looks down its own -z, so xyaxes flips y.
CLAW_POS_IN_BODY = (0.0, 0.0, 0.03)   # just outside the housing mesh (its z reaches 27 mm)
CLAW_XYAXES = (1, 0, 0, 0, -1, 0)

# --- crate (K7 2026-10-20: on the robot's right, i.e. down the aisle, +x) ---
# Its spot and size: truss_scene.CRATE_CENTRE / CRATE_SIZE (passed to compose). ⚠️ unverified: a punnet tray, guess.
CRATE_WALL = 0.003
CRATE_RGBA = "0.20 0.35 0.65 1"


def _box(name, lo, hi, rgba=PLY_RGBA, collide=True):
    lo, hi = np.asarray(lo), np.asarray(hi)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    col = "" if collide else ' contype="0" conaffinity="0"'
    return (f'<geom name="{name}" type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" '
            f'size="{h[0]:.4f} {h[1]:.4f} {h[2]:.4f}" rgba="{rgba}"{col}/>')


def greenhouse_xml():
    g = []
    yo = max(abs(r) for r in ROWS) + POST_W / 2
    apex = BAND[1] + yo * np.tan(np.radians(ROOF_DEG))
    for k, x0 in enumerate((-T, HOUSE_L)):           # end frames: posts, base tie, crop band, rafters
        x1 = x0 + T
        for j, r in enumerate(ROWS):
            g.append(_box(f"ef{k}_post{j}", (x0, r - POST_W / 2, 0), (x1, r + POST_W / 2, BAND[1])))
        g.append(_box(f"ef{k}_tie", (x0, -yo - EAR, 0), (x1, yo + EAR, BASE_H)))
        g.append(_box(f"ef{k}_band", (x0, -yo, BAND[0]), (x1, yo, BAND[1])))
        g.append(_box(f"ef{k}_king", (x0, -POST_W / 4, BAND[1]), (x1, POST_W / 4, apex)))
        for s in (1, -1):
            half = np.hypot(yo, apex - BAND[1]) / 2
            g.append(f'<geom name="ef{k}_rafter{s:+d}" type="box" '
                     f'pos="{x0 + T/2:.4f} {s*yo/2:.4f} {(BAND[1]+apex)/2:.4f}" '
                     f'size="{T/2:.4f} {half:.4f} 0.02" euler="{-s*np.radians(ROOF_DEG):.4f} 0 0" rgba="{PLY_RGBA}"/>')
    for j, r in enumerate(ROWS):                     # crop rails (T: flange under, web on top) + anchor rails
        g.append(_box(f"crop{j}_flange", (0, r - FLANGE_W / 2, CROP_Z), (HOUSE_L, r + FLANGE_W / 2, CROP_Z + T)))
        g.append(_box(f"crop{j}_web", (0, r - T / 2, CROP_Z + T), (HOUSE_L, r + T / 2, CROP_Z + T + WEB_H)))
        g.append(_box(f"anchor{j}_web", (0, r - T / 2, 0), (HOUSE_L, r + T / 2, ANCHOR_WEB_H)))
        g.append(_box(f"anchor{j}_flange", (0, r - FLANGE_W / 2, ANCHOR_WEB_H),
                      (HOUSE_L, r + FLANGE_W / 2, ANCHOR_WEB_H + T)))
    g.append(_box("ridge", (0, -0.02, apex - 0.055), (HOUSE_L, 0.02, apex - 0.015)))
    g.append(mast_xml())                             # the birdseye's mast, behind row R0
    return "\n".join(g)


def crate_xml(centre, size):
    (cx, cy), (sx, sy, h), w = centre, size, CRATE_WALL
    g = [_box("crate_floor", (cx - sx/2, cy - sy/2, 0), (cx + sx/2, cy + sy/2, w), CRATE_RGBA)]
    g.append(_box("crate_wx0", (cx - sx/2, cy - sy/2, 0), (cx - sx/2 + w, cy + sy/2, h), CRATE_RGBA))
    g.append(_box("crate_wx1", (cx + sx/2 - w, cy - sy/2, 0), (cx + sx/2, cy + sy/2, h), CRATE_RGBA))
    g.append(_box("crate_wy0", (cx - sx/2, cy - sy/2, 0), (cx + sx/2, cy - sy/2 + w, h), CRATE_RGBA))
    g.append(_box("crate_wy1", (cx - sx/2, cy + sy/2 - w, 0), (cx + sx/2, cy + sy/2, h), CRATE_RGBA))
    return "\n".join(g)


def base_cam_pos():
    return np.asarray(ARM_BASE, float) + np.asarray(BASE_CAM_OFFSET, float)


def _look_xyaxes(pos, aim):
    """MuJoCo xyaxes for a camera at pos looking at aim, image up as close to world up as it gets (a camera looks
    down its own -z)."""
    f = np.asarray(aim, float) - pos
    f /= np.linalg.norm(f)
    x = np.cross(f, (0.0, 0.0, 1.0))
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return x, y, f


def fixed_cam(name):
    """(lens position, aim) of a fixed camera that travels with the arm: "base", or one of CART_CAMS."""
    if name == "base":
        return base_cam_pos(), np.asarray(BASE_CAM_AIM, float)
    off, aim = CART_CAMS[name]
    return np.asarray(ARM_BASE, float) + np.asarray(off, float), np.asarray(aim, float)


def fixed_cam_xml(name):
    p, aim = fixed_cam(name)
    x, y, _ = _look_xyaxes(p, aim)
    ax = " ".join(f"{v:.5f}" for v in np.r_[x, y])
    return f'<camera name="{name}" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" xyaxes="{ax}" fovy="{BIRDSEYE_FOVY}"/>'


def cam_mount_xml(name):
    """A fixed camera's bracket: a post from the table and the camera housing behind the lens. Solid (the planner
    avoids it like the rest of the scenery). Only in the scenes of a rig that has this camera (truss_scene.build
    mounts), so scenes of the other rigs are unchanged."""
    p, aim = fixed_cam(name)
    x, y, f = _look_xyaxes(p, aim)
    c = p - f * (MAST_LENS_GAP + CAM_BOARD[2] / 2)
    ax = " ".join(f"{v:.5f}" for v in np.r_[x, y])
    grey = "0.25 0.25 0.27 1"
    return "\n".join([
        f'<geom name="{name}_cam_housing" type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" xyaxes="{ax}" '
        f'size="{CAM_BOARD[0] / 2} {CAM_BOARD[1] / 2} {CAM_BOARD[2] / 2}" rgba="{grey}"/>',
        f'<geom name="{name}_cam_post" type="cylinder" fromto="{c[0]:.4f} {c[1]:.4f} 0 {c[0]:.4f} {c[1]:.4f} '
        f'{c[2] - CAM_BOARD[1] / 2:.4f}" size="{BASE_POST_R}" rgba="{grey}"/>',
    ])


def base_cam_xml():
    return fixed_cam_xml("base")


def base_mount_xml():
    """The base camera's bracket (rig "base"): see cam_mount_xml."""
    return cam_mount_xml("base")


def _birdseye_xyaxes():
    s, c = np.sin(np.radians(BIRDSEYE_TILT_DEG)), np.cos(np.radians(BIRDSEYE_TILT_DEG))
    # Looking +y (at the row), tilted down by the tilt: image right = +x, image up = (0, sin, cos).
    return f"1 0 0 0 {s:.5f} {c:.5f}"


def mast_xml():
    """The birdseye's mast: base plate, pole, bracket, camera housing and lens, all behind the lens point."""
    x, y, z = BIRDSEYE_POS
    yl = y - MAST_LENS_GAP                       # lens barrel front
    yb = yl - LENS_LEN - CAM_BOARD[2] / 2        # housing centre
    yp = y - MAST_BACK                           # pole axis
    grey, black = "0.6 0.6 0.62 1", "0.12 0.12 0.12 1"
    bw, bh, bd = CAM_BOARD
    return "\n".join([
        _box("mast_base", (x - MAST_BASE_XYT[0] / 2, yp - MAST_BASE_XYT[1] / 2, 0),
             (x + MAST_BASE_XYT[0] / 2, yp + MAST_BASE_XYT[1] / 2, MAST_BASE_XYT[2]), grey),
        f'<geom name="mast_pole" type="cylinder" fromto="{x} {yp} {MAST_BASE_XYT[2]} {x} {yp} {z}" '
        f'size="{MAST_POLE_R}" rgba="{grey}"/>',
        _box("mast_bracket", (x - 0.010, yp, z - 0.006), (x + 0.010, yb - bd / 2, z + 0.006), grey),
        _box("mast_cam", (x - bw / 2, yb - bd / 2, z - bh / 2), (x + bw / 2, yb + bd / 2, z + bh / 2), black),
        f'<geom name="mast_lens" type="cylinder" fromto="{x} {yl - LENS_LEN} {z} {x} {yl} {z}" size="{LENS_R}" '
        f'rgba="{black}"/>'])


def shoulder_world():
    yaw = np.radians(ARM_YAW_DEG)
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return np.asarray(ARM_BASE) + R @ SHOULDER_IN_BASE


def world_xml(static, tomatoes, eqs, scenery=True, excludes="", crate=None):
    """scenery=False: just the table (check_truss_cut.py tests the fingertips in free space). crate: (centre, size),
    None = no crate."""
    return f"""<mujoco model="blush_greenhouse">
  <compiler angle="radian"/>
  <option timestep="{TIMESTEP}" integrator="implicitfast" cone="{CONE}" impratio="{IMPRATIO}"/>
  <visual>
    <global offwidth="{OFF_W}" offheight="{OFF_H}" azimuth="200" elevation="-25"/>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <!-- A pale sky behind the greenhouse: the level birdseye sees past the frame, and an empty black
         background left the YOLO nothing like its training photos (2026-10-28). Colours as S.H.E.A.R
         (unverified). -->
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.85 0.90 0.95" rgb2="0.55 0.65 0.75"
             width="256" height="1536"/>
  </asset>
  <worldbody>
    <light name="top" pos="0.37 0 1.6" dir="0 0 -1" directional="true" diffuse="0.6 0.6 0.6"/>
    <!-- ⚠️ The side light was at (-0.4, 0.6, 0.9) aiming back toward -y. With the birdseye behind row R0
         facing +y (2026-10-28) that lit the fruit from behind, and the ripeness YOLO picked 0 of 100 layouts.
         Mirrored to the camera's side of the row. -->
    <light name="side" pos="-0.4 -0.6 0.9" dir="0.7 0.4 -0.6" diffuse="0.3 0.3 0.3" castshadow="false"/>
    <geom name="table" type="plane" pos="0.37 0 0" size="0.8 0.8 0.01" rgba="0.75 0.75 0.72 1"/>
    <camera name="birdseye" pos="{BIRDSEYE_POS[0]} {BIRDSEYE_POS[1]} {BIRDSEYE_POS[2]}"
            xyaxes="{_birdseye_xyaxes()}" fovy="{BIRDSEYE_FOVY}"/>
    {base_cam_xml()}
    {" ".join(fixed_cam_xml(n) for n in CART_CAMS)}
    {greenhouse_xml() if scenery else ''}
    {crate_xml(*crate) if scenery and crate else ''}
    {static}
    {tomatoes}
  </worldbody>
  <equality>{eqs}</equality>
  <contact>{excludes}</contact>
</mujoco>"""


def _finger_contact(g):
    g.friction, g.solref, g.solimp = FINGER_FRICTION, FINGER_SOLREF, FINGER_SOLIMP
    g.condim, g.priority = FINGER_CONDIM, FINGER_PRIORITY


def _plate(body, name, P, Q, t, ch, bits, origin, extend):
    """A TPU plate (box) from node P to node Q (jaw frame, m) on `body`, whose frame sits at `origin`.
    Returns its mass. `extend` lengthens it past both nodes so neighbouring plates overlap at the hinge."""
    L = ch["ladder"]
    a1 = (Q - P) / np.linalg.norm(Q - P)
    a2 = np.asarray(ch["axis"], float)
    a3 = np.cross(a1, a2)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.c_[a1, a2, a3].reshape(-1))
    half = (np.linalg.norm(Q - P) / 2 + extend, L["width"] / 2, t / 2)
    g = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=(P + Q) / 2 - origin, quat=quat, size=half,
                      rgba=TPU_RGBA)
    g.contype, g.conaffinity, g.group = bits[0], bits[1], 2   # drawn AND colliding: the plates are the finger
    _finger_contact(g)
    return 8 * np.prod(half) * L["density"]


def _ladder_body(parent, name, at, parent_origin, k, axis, geoms):
    """A plate body hinged at `at` (jaw frame), sprung with stiffness k (N.m/rad). geoms(body) adds its
    plates and returns their mass."""
    body = parent.add_body(name=name, pos=at - parent_origin)
    j = body.add_joint(name=f"{name}_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=axis, pos=[0, 0, 0])
    armature = k / FINRAY_OMEGA_MAX ** 2
    # MuJoCo 3.8: stiffness / damping are [linear, ...] terms.
    j.stiffness, j.damping, j.armature = [k, 0, 0], [2 * FINRAY_DAMPING_RATIO * k / FINRAY_OMEGA_MAX, 0, 0], armature
    j.limited = True
    j.range = (-np.radians(FINRAY_RANGE_DEG), np.radians(FINRAY_RANGE_DEG))
    # ⚠️ Limits keep MuJoCo's default softness. Driven hard into the table by the arm's servos a
    # hinge can fold far past this (up to 132 deg in a 20 s random-motion test) and springs back
    # straight once clear. Near-hard limits (like the rib pins) were worse: the looped plates jammed
    # against them and stayed bent 11 deg.
    mass = geoms(body)
    # The plate's TPU mass, with the inertia of an 18 mm plate (the finger width) on every axis: a
    # 1.2-1.6 mm plate's thin-axis inertia is tiny, and the hinge armature dominates anyway.
    body.explicitinertial = True
    body.mass, body.inertia = mass, [mass * 0.018 ** 2 / 12] * 3
    return body


def _finray_ladder(s, jaw, part, ch, k_flank):
    """One fin-ray finger on its jaw body: the clamped block, then the ladder of plates (see the fin-ray constants)."""
    L = ch["ladder"]
    axis = np.asarray(ch["axis"], float)
    F, B = [np.array(p) for p in L["F"]], [np.array(p) for p in L["B"]]
    Fc, Bc = np.array(L["F_cap"]), np.array(L["B_cap"])
    bits = FIXED_FINGER_BITS if part == "fixed" else MOVING_FINGER_BITS
    tf, tr = L["flank_t"], L["rib_t"]
    s.add_mesh(name=f"finray_{part}_base", file=str(FINRAY / ch["base"]))
    g = jaw.add_geom(name=f"finray_{part}_base", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"finray_{part}_base",
                     rgba=TPU_RGBA)
    g.contype, g.conaffinity, g.group = bits[0], bits[1], 2   # the block the clevis clamps: solid, its hull is fine
    _finger_contact(g)
    # A hinge's spring stands for the plate bending next to it; plate bending stiffness goes with
    # thickness^3 / length, so a rib hinge gets the flank's k scaled by that ratio.
    cell = np.mean([np.linalg.norm(F[i + 1] - F[i]) for i in range(len(F) - 1)])
    k_rib = lambda P, Q: k_flank * (tr / tf) ** 3 * cell / np.linalg.norm(Q - P)   # noqa: E731
    n = len(F) - 1
    front, back = [], []
    parent, origin = jaw, np.zeros(3)
    for i in range(n + 1):                                   # front flank, root -> tip cap
        P, Q = F[i], (F[i + 1] if i < n else Fc)
        b = _ladder_body(parent, f"finray_{part}_f{i}", P, origin,
                         k_flank * (FINRAY_BUILT_IN_FACTOR if i == 0 else 1), axis,
                         lambda body, P=P, Q=Q, i=i: _plate(body, f"finray_{part}_f{i}_plate", P, Q, tf, ch, bits, P,
                                                            tf / 2))
        front.append(b)
        parent, origin = b, P
    cap = _ladder_body(parent, f"finray_{part}_cap", Fc, origin, k_flank * FINRAY_BUILT_IN_FACTOR, axis,
                       lambda body: _cap(body, part, ch, bits, Fc))
    parent, origin = jaw, np.zeros(3)
    for i in range(n + 1):                                   # back flank, root -> tip cap
        P, Q = B[i], (B[i + 1] if i < n else Bc)
        b = _ladder_body(parent, f"finray_{part}_b{i}", P, origin,
                         k_flank * (FINRAY_BUILT_IN_FACTOR if i == 0 else 1), axis,
                         lambda body, P=P, Q=Q, i=i: _plate(body, f"finray_{part}_b{i}_plate", P, Q, tf, ch, bits, P,
                                                            tf / 2))
        back.append(b)
        parent, origin = b, P
    for i in range(1, n + 1):                                # rib i: hinged on the front flank at F[i] ...
        rib = _ladder_body(front[i - 1], f"finray_{part}_r{i}", F[i], F[i - 1], k_rib(F[i], B[i]), axis,
                           lambda body, i=i: _plate(body, f"finray_{part}_r{i}_plate", F[i], B[i], tr, ch, bits,
                                                    F[i], 0.0))
        _connect(s, rib.name, back[i - 1].name, B[i] - F[i])  # ... and pinned to the back flank at B[i]
    _connect(s, cap.name, back[n].name, Bc - Fc)              # both flanks end in the solid tip cap


def _cap(body, part, ch, bits, origin):
    c = ch["ladder"]["cap"]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.array(c["R"], float).reshape(-1))
    g = body.add_geom(name=f"finray_{part}_cap_plate", type=mujoco.mjtGeom.mjGEOM_BOX,
                      pos=np.array(c["centre"]) - origin, quat=quat, size=c["half"], rgba=TPU_RGBA)
    g.contype, g.conaffinity, g.group = bits[0], bits[1], 2
    _finger_contact(g)
    return 8 * np.prod(c["half"]) * ch["ladder"]["density"]


def add_cut_hold(s, chain):
    """Blade + spring pad on each fin-ray tip cap (BLADE_* / PAD_*). Geoms arm/blade_{part}, arm/pad_{part}."""
    for part in ("fixed", "moving"):
        c, Fc = chain[part]["ladder"]["cap"], np.array(chain[part]["ladder"]["F_cap"])
        R = np.array(c["R"], float)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.reshape(-1))
        o = np.array(c["centre"]) - Fc                  # the cap plate's centre in the cap body
        s_in = 1.0 if part == "fixed" else -1.0         # cap plate x points at the other finger (fixed) or away
        face = s_in * c["half"][0]
        cap = s.body(f"finray_{part}_cap")
        zc, hz = np.mean(TIP_Z), (TIP_Z[1] - TIP_Z[0]) / 2
        yb = BLADE_Y[part]
        g = cap.add_geom(name=f"blade_{part}", type=mujoco.mjtGeom.mjGEOM_BOX,
                         pos=o + R @ [face + s_in * BLADE_PROTRUDE / 2, np.mean(yb), zc], quat=quat,
                         size=[BLADE_PROTRUDE / 2, (yb[1] - yb[0]) / 2, hz], rgba=STEEL_RGBA)
        g.contype, g.conaffinity, g.group = BLADE_BITS[0], BLADE_BITS[1], 2
        _finger_contact(g)
        g.friction = (0.3, 0.005, 0.0001)              # steel, guess (unverified)
        g.solimp = BLADE_SOLIMP
        rest = BLADE_PROTRUDE + PAD_PROUD              # pad face past the cap face at rest
        pad = cap.add_body(name=f"pad_{part}_slide", pos=o + R @ [face, np.mean(PAD_Y), zc], quat=quat)
        j = pad.add_joint(name=f"pad_{part}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[s_in, 0, 0])
        j.stiffness, j.springref = [PAD_K, 0, 0], PAD_PRELOAD
        j.damping = [2 * 0.7 * np.sqrt(PAD_K * PAD_ARMATURE), 0, 0]
        j.armature, j.limited, j.range = PAD_ARMATURE, True, (-rest, 0.0)   # pushed back at most flush with the cap
        pg = pad.add_geom(name=f"pad_{part}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[s_in * (rest - PAD_T / 2), 0, 0],
                          size=[PAD_T / 2, (PAD_Y[1] - PAD_Y[0]) / 2, hz], mass=0.001, rgba=PAD_RGBA)
        pg.contype, pg.conaffinity, pg.group = PAD_BITS[0], PAD_BITS[1], 2
        _finger_contact(pg)
        pg.friction = PAD_FRICTION
        for end, zl in (("lo", -hz + PAD_LIP[1] / 2), ("hi", hz - PAD_LIP[1] / 2)):   # the channel's two lips
            lg = pad.add_geom(name=f"pad_{part}_lip_{end}", type=mujoco.mjtGeom.mjGEOM_BOX,
                              pos=[s_in * (rest + PAD_LIP[0] / 2), 0, zl],
                              size=[PAD_LIP[0] / 2, (PAD_Y[1] - PAD_Y[0]) / 2, PAD_LIP[1] / 2], mass=0.0002,
                              rgba=PAD_RGBA)
            lg.contype, lg.conaffinity, lg.group = PAD_BITS[0], PAD_BITS[1], 2
            _finger_contact(lg)
            lg.friction = PAD_FRICTION


CUT_HOLD_V6 = HERE / "assets" / "cut_hold"   # jaw v6: hardware/end_effector/cut_hold/cut_hold_gripper.py build
# A/B of a jaw variant without touching the committed build: BLUSH_CUT_HOLD_DIR = a copy of assets/cut_hold with its own
# jaw.json (e.g. stiffer pad springs, 2026-11-25), for one process (fruit_off_trace, base_grid, check_truss_cut)
if os.environ.get("BLUSH_CUT_HOLD_DIR"):
    CUT_HOLD_V6 = pathlib.Path(os.environ["BLUSH_CUT_HOLD_DIR"])
JAWS = ("v5", "v6")   # v5 = fin-ray-ladder fingers with blade + pads on the 16 mm tips (every dataset so far);
                      # v6 (K7 2026-11-24) = rigid PLA jaws, blade + clamp pads along a 36 mm zone, flared tips


def jaw_of(m):
    """Which jaw a compiled scene model carries ("v5" or "v6", JAWS), from its geoms."""
    try:
        m.geom("arm/finger_fixed_main")
        return "v6"
    except KeyError:
        return "v5"


def add_jaw_v6(s):
    """The v6 cut-and-hold jaw on the stock jaw bodies, all geometry from cut_hold_gripper.py (jaw.json + STLs): the
    stock servo ends (visual), the rigid fingers as two convex pieces each, and per finger a blade and a spring pad
    along the zone. Same geom names, contact bits and materials as add_cut_hold, so truss.TrussCutter, rescue.py and
    the checks see the same parts; only where they sit and how far the pads stand proud and travel differ."""
    spec = json.loads((CUT_HOLD_V6 / "jaw.json").read_text())
    for body, part in (("gripper", "fixed"), ("moving_jaw_so101_v1", "moving")):
        b = s.body(body)
        s.add_mesh(name=f"cuthold_stub_{part}", file=str(CUT_HOLD_V6 / f"stub_{part}.stl"))
        g = b.add_geom(name=f"stub_{part}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"cuthold_stub_{part}",
                       rgba=PLA_RGBA)
        g.contype, g.conaffinity, g.group = 0, 0, 2   # visual only, as the fin-ray stubs
        bits = FIXED_FINGER_BITS if part == "fixed" else MOVING_FINGER_BITS
        for piece in ("main", "flare"):
            s.add_mesh(name=f"cuthold_{part}_{piece}", file=str(CUT_HOLD_V6 / f"finger_{part}_{piece}.stl"))
            g = b.add_geom(name=f"finger_{part}_{piece}", type=mujoco.mjtGeom.mjGEOM_MESH,
                           meshname=f"cuthold_{part}_{piece}", rgba=PLA_RGBA)
            g.contype, g.conaffinity, g.group = bits[0], bits[1], 2
            _finger_contact(g)
        sp = spec[part]
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.asarray(sp["R"], float).reshape(-1))
        s_in, bl, pd = sp["s_in"], sp["blade"], sp["pad"]
        g = b.add_geom(name=f"blade_{part}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=bl["centre"], quat=quat,
                       size=bl["half"], rgba=STEEL_RGBA)
        g.contype, g.conaffinity, g.group = BLADE_BITS[0], BLADE_BITS[1], 2
        _finger_contact(g)
        g.friction = (0.3, 0.005, 0.0001)              # steel, as add_cut_hold (guess, unverified)
        g.solimp = BLADE_SOLIMP
        pad = b.add_body(name=f"pad_{part}_slide", pos=pd["centre"], quat=quat)
        j = pad.add_joint(name=f"pad_{part}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[s_in, 0, 0])
        k = pd["k_n_per_m"]
        j.stiffness, j.springref = [k, 0, 0], pd["preload_n"] / k    # preload: the spring rests past the stop
        j.damping = [2 * 0.7 * np.sqrt(k * PAD_ARMATURE), 0, 0]
        j.armature, j.limited, j.range = PAD_ARMATURE, True, (-pd["travel_m"], 0.0)
        half = pd["half"]
        pg = pad.add_geom(name=f"pad_{part}", type=mujoco.mjtGeom.mjGEOM_BOX,
                          pos=[s_in * (pd["rest_m"] - half[0]), 0, 0], size=half, mass=0.001, rgba=PAD_RGBA)
        pg.contype, pg.conaffinity, pg.group = PAD_BITS[0], PAD_BITS[1], 2
        _finger_contact(pg)
        pg.friction = PAD_FRICTION


def _connect(s, body1, body2, anchor):
    e = s.add_equality(name=f"{body1}_pin", type=mujoco.mjtEq.mjEQ_CONNECT, name1=body1, name2=body2,
                       objtype=mujoco.mjtObj.mjOBJ_BODY)
    e.data[0:3] = anchor              # in body1's frame; MuJoCo finds the matching point on body2 at compile
    e.solref, e.solimp = FINRAY_LOOP_SOLREF, FINRAY_LOOP_SOLIMP


_FINRAY_K = {}


def finray_stiffness(part, ch, target_n_per_mm=None, F_test=2.0):
    """The flank hinge stiffness (N.m/rad) that makes this finger target_n_per_mm stiff when pushed at
    mid-length, found by pushing a lone copy of the finger (cached per process). The response is
    linear in the springs, so one trial push + one correction gets within ~1 %."""
    target = (FINRAY_K_MID_N_PER_MM if target_n_per_mm is None else target_n_per_mm) * 1000.0
    key = (part, target)
    if key in _FINRAY_K:
        return _FINRAY_K[key]
    k = 0.05
    for _ in range(3):
        K = _push_test(part, ch, k, F_test)
        k *= target / K
    _FINRAY_K[key] = k
    return k


def _push_test(part, ch, k_flank, F_test, seconds=1.0):
    """Stiffness (N/m) of a lone finger pushed into its front flank at mid-length."""
    spec = mujoco.MjSpec()
    spec.option.timestep, spec.option.gravity = TIMESTEP, (0, 0, 0)
    jaw = spec.worldbody.add_body(name="jaw")
    _finray_ladder(spec, jaw, part, ch, k_flank)
    m = spec.compile()
    d = mujoco.MjData(m)
    L = ch["ladder"]
    F = [np.array(p) for p in L["F"]] + [np.array(L["F_cap"])]
    s_len = np.cumsum([0] + [np.linalg.norm(F[i + 1] - F[i]) for i in range(len(F) - 1)])
    i = int(np.searchsorted(s_len, s_len[-1] / 2) - 1)          # the front plate holding the mid point
    u = (s_len[-1] / 2 - s_len[i]) / (s_len[i + 1] - s_len[i])
    p_mid = F[i] + u * (F[i + 1] - F[i])
    inward = np.array(L["B"][0]) - F[0]
    d_front = (F[-1] - F[0]) / np.linalg.norm(F[-1] - F[0])
    inward -= (inward @ d_front) * d_front
    inward /= np.linalg.norm(inward)
    b = m.body(f"finray_{part}_f{i}").id
    mujoco.mj_forward(m, d)
    local = (p_mid - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
    for _ in range(int(seconds / TIMESTEP)):
        d.qfrc_applied[:] = 0
        mujoco.mj_applyFT(m, d, F_test * inward, np.zeros(3), d.xpos[b] + d.xmat[b].reshape(3, 3) @ local, b,
                          d.qfrc_applied)
        mujoco.mj_step(m, d)
    p_now = d.xpos[b] + d.xmat[b].reshape(3, 3) @ local
    return F_test / max((p_now - p_mid) @ inward, 1e-9)


def arm_spec(cut_hold=False, jaw="v5"):
    """cut_hold: the truss harvest's rigid fingers with blade + pads at the tips (every truss scene); False = the soft
    2 N/mm fin-ray fingers (only expert.ArmIK's kinematics model uses it: the joints and gripper frame are the same).
    jaw (with cut_hold): "v5" the fin-ray-ladder jaw every dataset so far used, "v6" add_jaw_v6 (JAWS)."""
    if jaw not in JAWS:
        raise ValueError(f"jaw={jaw!r}: one of {JAWS}")
    if not SO101_XML.exists():
        raise FileNotFoundError(f"{SO101_XML} missing: run ./fetch_so101.sh in sim/ first")
    s = mujoco.MjSpec.from_file(str(SO101_XML))
    # Swap the stock jaw parts for the fin-ray stubs + TPU fingers (meshes from build_finray_meshes.py).
    for body, stock in (("gripper", "wrist_roll_follower_so101_v1"), ("moving_jaw_so101_v1", "moving_jaw_so101_v1")):
        for g in [g for g in s.body(body).geoms if g.meshname == stock]:
            s.delete(g)
    if cut_hold and jaw == "v6":
        add_jaw_v6(s)
    else:
        chain = json.loads((FINRAY / "chain.json").read_text())
        for body, part in (("gripper", "fixed"), ("moving_jaw_so101_v1", "moving")):
            b = s.body(body)
            s.add_mesh(name=f"finray_stub_{part}", file=str(FINRAY / f"stub_{part}.stl"))
            g = b.add_geom(name=f"stub_{part}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"finray_stub_{part}",
                           rgba=PLA_RGBA)
            g.contype, g.conaffinity, g.group = 0, 0, 2   # visual only: its convex hull would swallow the jaw opening
            _finray_ladder(s, b, part, chain[part],
                           finray_stiffness(part, chain[part], RIGID_FINGER_K_N_PER_MM if cut_hold else None))
        if cut_hold:
            add_cut_hold(s, chain)
    lo, hi = (np.array(v) / 1000 for v in PALM_BOX_MM)
    palm = s.body("gripper").add_geom(name="palm", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(lo + hi) / 2,
                                      size=(hi - lo) / 2, rgba=(1, 0, 0, 0.3))
    palm.contype, palm.conaffinity, palm.group = 1, 1, 3
    _finger_contact(palm)
    # Joint limits = what the real follower reaches (follower_white ranges), not the CAD limits:
    # shoulder_lift and wrist_roll go 2-7 deg further on our arm, and a sim that clips there would
    # record different states than the real arm for the same leader motion.
    import arm_map
    rlo, rhi = arm_map.FollowerMap().rad_limits()
    for k, j in enumerate(arm_map.JOINTS[:5]):
        jr = s.joint(j).range
        s.joint(j).range = (min(jr[0], rlo[k]), max(jr[1], rhi[k]))
        s.actuator(j).ctrlrange = s.joint(j).range
    s.joint("gripper").range = GRIPPER_RANGE_RAD
    a = s.actuator("gripper")
    a.ctrlrange = GRIPPER_RANGE_RAD
    a.forcerange = (-GRIPPER_TORQUE, GRIPPER_TORQUE)
    cam = s.body("wrist_camera").add_camera(name="claw", pos=CLAW_POS_IN_BODY, fovy=CLAW_FOVY)
    cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    cam.alt.xyaxes = CLAW_XYAXES
    return s


# WHAT-IF ONLY (base_grid --whatif-weld, 2026-11-25): every truss also gets an inactive weld to the gripper, which
# base_grid switches on once the target is cut and off when the jaw opens at the crate = a truss that cannot turn,
# slide or swing in the grip. It bounds what ANY pad design could buy; never on in data or tests. Off by default.
HOLD_WELD = False
HOLD_WELD_SOLREF = (0.004, 1.0)                  # as truss.CUT_WELD_SOLREF (stiff, at the 2 ms step's floor)
HOLD_WELD_SOLIMP = (0.99, 0.999, 0.0001, 0.5, 2)


def compose(static, tomatoes, eqs, arm=True, scenery=True, cut_hold=False, excludes="", crate=None, jaw="v5"):
    world = mujoco.MjSpec.from_string(world_xml(static, tomatoes, eqs, scenery, excludes, crate))
    if arm:
        yaw = np.radians(ARM_YAW_DEG)
        fr = world.worldbody.add_frame(pos=ARM_BASE, quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        world.attach(arm_spec(cut_hold, jaw), frame=fr, prefix="arm/")
        if HOLD_WELD:
            for b in [b.name for b in world.bodies if b.name.endswith("_truss")]:
                world.add_equality(name=f"{b}_hold", type=mujoco.mjtEq.mjEQ_WELD, name1=b, name2="arm/gripper",
                                   objtype=mujoco.mjtObj.mjOBJ_BODY, active=False,
                                   solref=HOLD_WELD_SOLREF, solimp=HOLD_WELD_SOLIMP)
    m = world.compile()
    return m, mujoco.MjData(m)


def arm_ids(m):
    """qpos / ctrl indices of the 6 arm joints, in arm_map.JOINTS order."""
    import arm_map
    q = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"arm/{j}")] for j in arm_map.JOINTS])
    u = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"arm/{j}") for j in arm_map.JOINTS])
    return q, u
