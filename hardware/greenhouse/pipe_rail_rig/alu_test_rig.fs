FeatureScript 3083;
import(path : "onshape/std/geometry.fs", version : "3083.0");

/*
 * Vinea test rig, aluminium version (2026-11-30): one arm bay out of the 8 x 1 m S-Polytec 30x30 Nut 8 profiles the
 * user bought (Amazon order 2026-11-24, "S-Polytec aluminium construction profile 30 x 30 mm, slot 8, 1 m, 4 pieces"
 * x 2). 8 m of 1 m bars cannot make the two-arm v4 house (pipe_rail_rig.fs: 1288 mm rails, > 9 m of wood), so
 * this is one bay with ONE arm, keeping what the simulator fixes:
 *   end frames 375 mm from the arm on both sides (v4, sim 370), rows 400 mm apart (arm 200 from each),
 *   string rails 520 mm above the arm base, stems 30 mm off the row line.
 * Two arms later = swap the four 810 mm rails for 1260 mm ones; posts, ties and brackets stay.
 *
 * Frame: each row frame is a floor rail + string rail (810, full length) with two posts (610) standing between them;
 * the row frames are joined at both ends by a top tie and a floor tie (370). Every joint is a 30 corner bracket
 * (two M6 screws into drop-in nuts): 3 per corner (post-rail, post-tie, tie-rail), 8 corners = 24.
 * Pipe rail: two 19 mm conduits sit straight on the two floor ties and on two sleepers (the 188 mm rail offcuts);
 * each fixing is an M6x10 button head dropped through a 12 mm hole in the tube's top into a drop-in nut, so the head
 * sits inside the tube, out of the grooved wheels' path.
 * Cart, wheels, dowel stems, printed trusses: as in v4 (wood/printed), the deck shortened to one arm.
 * Camera post for dataset v6: the README's proposal (not built), placed the same way as v4's arm 1.
 *
 * Axes: x along the rows (0 = inside face of the closed-end posts), y across (row A at 0, row B at 400), z up from the
 * floor. Units mm. "Exploded view" moves every group apart by "Explode distance" and lifts the whole rig by it.
 */

const A = 30;                     // S-Polytec profile 30 x 30 Nut 8 (order 2026-11-24)
const SLOT_W = 8;                 // slot opening (Nut 8, from the listing)
const LIP = 2.6;                  // slot lip thickness, approximate (drawing only, unverified)
const CAV_W = 11;                 // slot cavity width, drawing only (unverified); > 11.8 cuts the corners off the core
const CAV_D = 7.6;                // slot depth from the face, approximate (drawing only)
const CORE_R = 3.4;               // centre bore, approximate (drawing only)
const BAR = 1000;                 // profile length as bought
const KERF = 1.5;                 // hacksaw kerf, assumed
const L = 750;                    // inside length: 375 mm each side of the arm (v4 / sim)
const P = 400;                    // row pitch (sim: arm 200 mm from each row)
const POST = 610;                 // post length = string rail underside (640) - floor rail top (30)
const RAIL = L + 2 * A;           // 810
const TIE = P - A;                // 370
const SLEEPER = BAR - RAIL - KERF;      // the rail bar's offcut, ~188
const PLANK_T = 18;               // deck plank 18 x 119 (Gamma B270673, v4 list item 2)
const PLANK_W = 119;
const TUBE_R = 9.5;               // conduit 19 mm (Gamma B461108)
const TUBE_IN = 8;                // conduit inside radius, approximate
const STEM_R = 4;                 // beech dowel 8 mm (Gamma B203982)
const STEM_OFF = 30;              // stem off the row line toward the aisle (v4)
const GAUGE = 160;                // tube centre to centre (v4)
const WHEEL_R = 25;               // printed wheel 50 mm (v4)
const FRUIT_R = 11;               // printed cherry tomato 22 mm (v4)
const BR_LEG = 28;                // 30-series corner bracket leg, approximate (buy as a set with screws + nuts)
const BR_W = 26;
const BR_T = 4;
const FONT = "OpenSans-Regular.ttf";

annotation { "Feature Type Name" : "Alu Test Rig 30x30" }
export const aluTestRig = defineFeature(function(context is Context, id is Id, definition is map)
    precondition
    {
        annotation { "Name" : "Exploded view" }
        definition.exploded is boolean;
        annotation { "Name" : "Explode distance" }
        isLength(definition.explodeDist, { (millimeter) : [20, 220, 1000] } as LengthBoundSpec);
        annotation { "Name" : "Show cut plan", "Default" : true }
        definition.showCutPlan is boolean;
        annotation { "Name" : "Show measurements (cm)", "Default" : true }
        definition.showDims is boolean;
    }
    {
        const E = definition.exploded ? definition.explodeDist / millimeter : 0;
        const reg = new box({ "base" : id, "n" : 0, "off" : [0, 0, 0], "lift" : E });
        const withDims = definition.showDims;                     // a cm label on every profile, dimension lines when assembled
        const NY = [0, -1, 0];                                 // label normals / text directions
        const PZ = [0, 0, 1];
        const PX = [1, 0, 0];
        const PY = [0, 1, 0];

        const alu = color(0.80, 0.82, 0.85);
        const alu2 = color(0.70, 0.73, 0.77);
        const steel = color(0.35, 0.36, 0.40);
        const ply = color(0.78, 0.62, 0.40);
        const wood2 = color(0.80, 0.64, 0.42);
        const grey = color(0.62, 0.63, 0.66);
        const dark = color(0.18, 0.18, 0.2);
        const printCol = color(0.25, 0.45, 0.85);

        const PRO = "S-Polytec 30x30 Nut 8, 1 m";
        const aisle = P / 2;
        const armX = L / 2;

        // heights (everything hangs off the arm base, as in v4; the 30 mm floor ties replace v4's 44 mm sleepers)
        const tubeZ = A + TUBE_R;                              // 39.5: tubes sit on the floor ties / sleepers
        const wheelZ = tubeZ + TUBE_R - 5 + WHEEL_R;           // groove 5 mm down over the tube (v4)
        const deckZ = wheelZ + WHEEL_R + 8;                    // 102
        const armZ = deckZ + PLANK_T;                          // 120
        const cropZ = armZ + 520;                              // 640 = string rail underside = post top

        // ---------- frame ----------
        // ends: [x of the post's inner face, outward sign]; rows: [y of the row line, outward sign, name]
        const ends = [[0, -1, "closed end"], [L, 1, "open end"]];
        const rows = [[0, -1, "A"], [P, 1, "B"]];
        const postCode = [["P1", "P2"], ["P3", "P4"]];          // [row][end]; bars 1-4
        var mOff = {};                                         // member offsets, for the brackets
        for (var r = 0; r < 2; r += 1)
        {
            const ry = rows[r][0];
            const s = rows[r][1];
            const rn = rows[r][2];
            mOff["floor" ~ r] = [0, s * E, -E];
            mOff["string" ~ r] = [0, s * E, E];
            setOff(reg, mOff["floor" ~ r]);
            profile(context, reg, r == 0 ? "R3" : "R4", "floor rail row " ~ rn, [-A, ry - A / 2, 0], [L + A, ry + A / 2, A], alu, PRO);
            if (withDims)                                          // row A: on its outer (front) face; row B: on top
                sticker(context, reg, (r == 0 ? "R3" : "R4") ~ "  floor rail  " ~ cm(RAIL) ~ " cm", r == 0 ? [L / 2, ry - A / 2, A / 2] : [L / 2, ry, A], r == 0 ? NY : PZ, PX, 13, 300);
            setOff(reg, mOff["string" ~ r]);
            profile(context, reg, r == 0 ? "R1" : "R2", "string rail row " ~ rn ~ " (stems hang from it)", [-A, ry - A / 2, cropZ], [L + A, ry + A / 2, cropZ + A], alu, PRO);
            if (withDims)
                sticker(context, reg, (r == 0 ? "R1" : "R2") ~ "  string rail  " ~ cm(RAIL) ~ " cm", r == 0 ? [L / 2 - 150, ry - A / 2, cropZ + A / 2] : [L / 2, ry, cropZ + A], r == 0 ? NY : PZ, PX, 13, 300);
            for (var e = 0; e < 2; e += 1)
            {
                const xf = ends[e][0];
                const ex = ends[e][1];
                const x0 = ex < 0 ? -A : L;
                mOff["post" ~ r ~ e] = [ex * E, s * E, 0];
                setOff(reg, mOff["post" ~ r ~ e]);
                profile(context, reg, postCode[r][e], "post row " ~ rn ~ ", " ~ ends[e][2], [x0, ry - A / 2, A], [x0 + A, ry + A / 2, cropZ], alu2, PRO);
                if (withDims)                                      // on the face toward the front (-y), text running up
                    sticker(context, reg, postCode[r][e] ~ "  post  " ~ cm(POST) ~ " cm", [x0 + A / 2, ry - A / 2, A + POST / 2], NY, PZ, 13, 260);
            }
        }
        const tieCode = [["T1", "T2"], ["F1", "F2"]];          // [top/floor][end]; bars 1-4
        for (var e = 0; e < 2; e += 1)
        {
            const ex = ends[e][1];
            const x0 = ex < 0 ? -A : L;
            mOff["top" ~ e] = [ex * E, 0, E];
            mOff["ftie" ~ e] = [ex * E, 0, -E];
            setOff(reg, mOff["top" ~ e]);
            profile(context, reg, tieCode[0][e], "top tie, " ~ ends[e][2], [x0, A / 2, cropZ], [x0 + A, P - A / 2, cropZ + A], alu2, PRO);
            if (withDims)
                sticker(context, reg, tieCode[0][e] ~ "  top tie  " ~ cm(TIE) ~ " cm", [x0 + A / 2, P / 2, cropZ + A], PZ, PY, 13, 220);
            setOff(reg, mOff["ftie" ~ e]);
            profile(context, reg, tieCode[1][e], "floor tie, " ~ ends[e][2] ~ " (carries the tubes)", [x0, A / 2, 0], [x0 + A, P - A / 2, A], alu2, PRO);
            if (withDims)                                          // between the two tubes
                sticker(context, reg, tieCode[1][e] ~ " floor tie " ~ cm(TIE), [x0 + A / 2, P / 2, A], PZ, PY, 11, 115);
        }

        // ---------- corner brackets: 3 per corner, 8 corners ----------
        const BRN = "30 corner bracket Nut 8 + 2 x M6 screw + 2 x drop-in nut";
        for (var r = 0; r < 2; r += 1)
        {
            const ry = rows[r][0];
            const sy = -rows[r][1];                            // toward the aisle
            const fy = ry + sy * A / 2;                        // aisle face of the row members
            for (var e = 0; e < 2; e += 1)
            {
                const ex = ends[e][1];
                const sx = -ex;                                // toward the inside
                const fx = ends[e][0];                         // inner face of the post
                const xc = ex < 0 ? -A / 2 : L + A / 2;
                for (var lv = 0; lv < 2; lv += 1)              // 0 floor level, 1 top level
                {
                    const sz = lv == 0 ? 1 : -1;
                    const fz = lv == 0 ? A : cropZ;
                    const band = lv == 0 ? A / 2 : cropZ + A / 2;
                    const rail = mOff[(lv == 0 ? "floor" : "string") ~ r];
                    const tie = mOff[(lv == 0 ? "ftie" : "top") ~ e];
                    const post = mOff["post" ~ r ~ e];
                    const where = "row " ~ rows[r][2] ~ ", " ~ ends[e][2] ~ ", " ~ (lv == 0 ? "floor" : "top");
                    bracket(context, reg, [fx, ry, fz], [sx, 0, 0], [0, 0, sz], 1, mid(post, rail, E), BRN ~ " | post to " ~ (lv == 0 ? "floor" : "string") ~ " rail, " ~ where, steel);
                    bracket(context, reg, [xc, fy, fz], [0, sy, 0], [0, 0, sz], 0, mid(post, tie, E), BRN ~ " | post to " ~ (lv == 0 ? "floor" : "top") ~ " tie, " ~ where, steel);
                    bracket(context, reg, [fx, fy, band], [sx, 0, 0], [0, sy, 0], 2, mid(tie, rail, E), BRN ~ " | tie to rail, " ~ where, steel);
                }
            }
        }

        // ---------- pipe rail: two hollow tubes on the floor ties + two sleepers ----------
        const tubeX0 = -A + 5;
        const tubeX1 = L + 300;                                // runs 300 mm out past the open end's inner face (v4)
        const sleeperX = [armX, L + 270];                      // under the arm, and near the tubes' far end
        const slOff = [0, 0, -E];
        setOff(reg, slOff);
        for (var k = 0; k < 2; k += 1)
        {
            profile(context, reg, k == 0 ? "S1" : "S2", "tube sleeper (offcut of rail bar " ~ (k + 5) ~ ")", [sleeperX[k] - A / 2, aisle - SLEEPER / 2, 0], [sleeperX[k] + A / 2, aisle + SLEEPER / 2, A], alu2, PRO);
            if (withDims)
                sticker(context, reg, (k == 0 ? "S1" : "S2") ~ " sleeper " ~ cm(SLEEPER), [sleeperX[k], aisle, A], PZ, PY, 11, 115);
        }
        const fixX = [-A / 2, sleeperX[0], L + A / 2, sleeperX[1]];
        const fixOff = [mOff["ftie0"], slOff, mOff["ftie1"], slOff];
        for (var t = 0; t < 2; t += 1)
        {
            const ty = aisle + (t == 0 ? -1 : 1) * GAUGE / 2;
            const tOff = [0, (t == 0 ? -1 : 1) * 0.25 * E, -0.5 * E];
            setOff(reg, tOff);
            hollowTube(context, reg, "TUBE" ~ (t + 1), [tubeX0, ty, tubeZ], [tubeX1, ty, tubeZ], fixX, grey);
            for (var f = 0; f < 4; f += 1)
            {
                setOff(reg, mid(tOff, fixOff[f], 0));
                const zb = tubeZ - TUBE_IN;                    // inside floor of the tube
                cylPart(context, reg, [fixX[f], ty, zb], [fixX[f], ty, zb + 1.6], 6, "M6 washer (inside the tube)", steel);
                cylPart(context, reg, [fixX[f], ty, zb + 1.6], [fixX[f], ty, zb + 4.9], 5.25, "M6x10 button head (head inside the tube, under the 12 mm access hole)", steel);
                cylPart(context, reg, [fixX[f], ty, A - 6], [fixX[f], ty, zb + 1.6], 3, "M6x10 button head (shank)", steel);
                boxPart(context, reg, [fixX[f] - 5.5, ty - 5.5, A - LIP - 4], [fixX[f] + 5.5, ty + 5.5, A - LIP], "M6 drop-in nut Nut 8", dark);
            }
        }

        // ---------- cart: one arm (two deck strips on a cleat, four printed wheels) ----------
        const deckX0 = armX - 140;                             // 140 behind the arm as in v4; the camera boom hangs here
        const deckX1 = L + 5;                                  // crate room to the arm's right (dataset: 13-36 cm)
        setOff(reg, [0, 0, 0.65 * E]);
        boxPart(context, reg, [deckX0, aisle - PLANK_W, deckZ], [deckX1, aisle, deckZ + PLANK_T], "D-1 | cart deck strip | cut " ~ round(deckX1 - deckX0) ~ " mm | Gamma B270673 18x119", ply);
        boxPart(context, reg, [deckX0, aisle, deckZ], [deckX1, aisle + PLANK_W, deckZ + PLANK_T], "D-2 | cart deck strip | cut " ~ round(deckX1 - deckX0) ~ " mm | Gamma B270673 18x119", ply);
        setOff(reg, [0, 0, 0.45 * E]);
        boxPart(context, reg, [armX - PLANK_W / 2, aisle - PLANK_W, deckZ - PLANK_T], [armX + PLANK_W / 2, aisle + PLANK_W, deckZ], "D-3 | deck cleat under the arm (arm bolts through) | cut 238 mm | Gamma B270673 18x119", wood2);
        for (var wx in [deckX0 + 50, deckX1 - 50])
        {
            for (var s in [-1, 1])
            {
                const wy = aisle + s * GAUGE / 2;
                setOff(reg, [0, 0, 0.1 * E]);
                cylPart(context, reg, [wx, wy - 8, wheelZ], [wx, wy + 8, wheelZ], WHEEL_R, "PRINT | U-groove wheel 50 mm (19 mm groove)", color(0.15, 0.15, 0.17));
                cylPart(context, reg, [wx, wy - 19, wheelZ], [wx, wy + 22, wheelZ], 3, "M6x60 axle bolt + lock nut", steel);
                setOff(reg, [0, 0, 0.28 * E]);
                boxPart(context, reg, [wx - 20, wy - 15, wheelZ - 8], [wx + 20, wy - 9, deckZ], "PRINT | wheel bracket plate (2 x 4x30 into the deck)", printCol);
                boxPart(context, reg, [wx - 20, wy + 9, wheelZ - 8], [wx + 20, wy + 15, deckZ], "PRINT | wheel bracket plate (2 x 4x30 into the deck)", printCol);
            }
        }

        // ---------- camera post for dataset v6 (README proposal, not built): boom under the deck end + M12 rod ----------
        const rod = [armX - 368, aisle + 96];                  // README: arm 1's rod at x 7, y 296 with the arm at 375
        const dir = [cos(14 * degree), -sin(14 * degree)];     // boom turned 14 deg from the aisle line, inward
        const inX = armX - PLANK_W / 2 - 2;                    // inner end 2 mm short of the cleat (README)
        const bl = (inX - rod[0]) / dir[0] + 20;               // boom length: rod 20 mm from its outer end
        setOff(reg, [0, 0, 0.45 * E]);
        const bid = nextId(reg);
        fCuboid(context, bid, { "corner1" : v3mm([0, -22, deckZ - 44]), "corner2" : v3mm([bl, 22, deckZ]) });
        opTransform(context, nextId(reg), { "bodies" : qCreatedBy(bid, EntityType.BODY),
                    "transform" : transform(v3mm([rod[0] - 20 * dir[0], rod[1] - 20 * dir[1], 0])) * rotationAround(line(vector(0, 0, 0) * meter, vector(0, 0, 1)), -14 * degree) });
        finish(context, reg, bid, "PROPOSAL | camera boom, 44x44 batten offcut, " ~ round(bl) ~ " mm, 3 screws through D-2", wood2);
        setOff(reg, [0, 0, 0.8 * E]);
        cylPart(context, reg, [rod[0], rod[1], deckZ - 44], [rod[0], rod[1], deckZ - 44 + 500], 6, "PROPOSAL | camera upright, M12 threaded rod 500 mm", steel);
        for (var cz in [armZ + 50, armZ + 420])
            boxPart(context, reg, [rod[0] + 2, rod[1] - 12, cz - 16], [rod[0] + 34, rod[1] + 20, cz + 16], "PROPOSAL | dataset v6 camera (lens at deck top + " ~ round(cz - armZ) ~ " mm)", dark);

        // ---------- stems + printed trusses, 4 per row, in front of the arm ----------
        const red = color(0.85, 0.12, 0.08);
        const green = color(0.45, 0.68, 0.22);
        const orange = color(0.95, 0.5, 0.1);
        var sn = 1;
        for (var r = 0; r < 2; r += 1)
        {
            const ry = rows[r][0];
            const s = rows[r][1];
            const toAisle = -s;
            const sy = ry + toAisle * STEM_OFF;
            var n = 0;
            for (var dx in [-150, -75, 0, 75])
            {
                const px = armX + dx;
                setOff(reg, [0, s * 0.55 * E, 0]);
                cylPart(context, reg, [px, sy, A / 2 - 8], [px, sy, cropZ + A / 2 + 8], STEM_R, "ST" ~ sn ~ " | stem, row " ~ rows[r][2] ~ " | cut 656 mm | beech dowel 8 mm", color(0.30, 0.55, 0.22));
                for (var lv = 0; lv < 2; lv += 1)
                {
                    const cz = lv == 0 ? A / 2 : cropZ + A / 2;
                    setOff(reg, [0, s * 0.8 * E, (lv == 0 ? -0.5 : 0.5) * E]);
                    const yf = ry + toAisle * A / 2;
                    boxPart(context, reg, [px - 10, min(yf, sy + toAisle * 8), cz - 12], [px + 10, max(yf, sy + toAisle * 8), cz + 12], "PRINT | stem clip (M6x12 + washer + drop-in nut in the aisle-side slot)", printCol);
                }
                setOff(reg, [0, s * 0.55 * E, 0]);
                sn += 1;
                var t = 0;
                for (var h in [armZ + 160 + 40 * (n % 2), armZ + 280 + 30 * (n % 2)])
                {
                    const kind = (n + t + r) % 3;               // 0 ready, 1 almost (tip green), 2 unripe
                    const fy = sy + toAisle * 35;
                    boxPart(context, reg, [px - 6, sy - 6, h - 6], [px + 6, sy + 6, h + 6], "PRINT | truss clip (grips the 8 mm stem)", dark);
                    cylPart(context, reg, [px, sy, h], [px, fy, h - 25], 2.5, "PRINT | truss stalk", color(0.35, 0.55, 0.25));
                    for (var f = 0; f < 7; f += 1)
                    {
                        const fdx = (f - 3) * 21;
                        const dz = -35 - 4 * abs(f - 3) - 12 * (f % 2);
                        const tip = (f == 0 || f == 6);
                        const col = kind == 0 ? red : (kind == 1 ? (tip ? green : red) : (f % 3 == 0 ? orange : green));
                        spherePart(context, reg, [px + fdx, fy + toAisle * 4 * (f % 2), h + dz], FRUIT_R, "PRINT | truss fruit", col);
                    }
                    t += 1;
                }
                n += 1;
            }
        }

        // ---------- dimension lines (cm), only when assembled ----------
        if (withDims && E == 0)
        {
            setOff(reg, [0, 0, 0]);
            // overall length, on the floor in front of row A
            dimLine(context, reg, [-A, -90, 1], [L + A, -90, 1], "81 cm overall", [L / 2, -112, 1], PZ, PX);
            ext(context, reg, [-A, -A / 2, 1], [-A, -100, 1]);
            ext(context, reg, [L + A, -A / 2, 1], [L + A, -100, 1]);
            // end frame to the arm, both sides, above row A
            const zA = cropZ + A + 45;
            dimLine(context, reg, [0, -A / 2, zA], [armX, -A / 2, zA], cm(armX) ~ " cm  end frame to arm", [armX / 2, -A / 2, zA + 16], NY, PX);
            dimLine(context, reg, [armX, -A / 2, zA], [L, -A / 2, zA], cm(L - armX) ~ " cm  arm to end frame", [armX + (L - armX) / 2, -A / 2, zA + 16], NY, PX);
            ext(context, reg, [0, -A / 2, cropZ + A], [0, -A / 2, zA + 10]);
            ext(context, reg, [L, -A / 2, cropZ + A], [L, -A / 2, zA + 10]);
            ext(context, reg, [armX, -A / 2, armZ + 60], [armX, -A / 2, zA + 10]);
            // arm to each row, above the arm
            const zR = cropZ + A + 90;
            dimLine(context, reg, [armX, 0, zR], [armX, aisle, zR], cm(aisle) ~ " cm arm to row A", [armX - 16, aisle / 2, zR], PZ, PY);
            dimLine(context, reg, [armX, aisle, zR], [armX, P, zR], cm(P - aisle) ~ " cm arm to row B", [armX - 16, aisle + (P - aisle) / 2, zR], PZ, PY);
            ext(context, reg, [armX, 0, cropZ + A], [armX, 0, zR + 10]);
            ext(context, reg, [armX, P, cropZ + A], [armX, P, zR + 10]);
            // overall width, just above the closed end's top tie
            const xW = -A - 40;
            dimLine(context, reg, [xW, -A / 2, cropZ + A], [xW, P + A / 2, cropZ + A], "43 cm overall (rows 40 cm apart)", [xW - 16, P / 2, cropZ + A], PZ, PY);
            ext(context, reg, [-A, -A / 2, cropZ + A], [xW - 10, -A / 2, cropZ + A]);
            ext(context, reg, [-A, P + A / 2, cropZ + A], [xW - 10, P + A / 2, cropZ + A]);
            // heights, outside the closed end at row A's corner
            const xH = -A - 70;
            dimLine(context, reg, [xH, -A / 2, 0], [xH, -A / 2, cropZ + A], "67 cm overall height", [xH - 18, -A / 2, (cropZ + A) / 2], NY, PZ);
            ext(context, reg, [-A, -A / 2, cropZ + A], [xH - 10, -A / 2, cropZ + A]);
            const xH2 = L + A + 150;                           // outside the open end
            dimLine(context, reg, [xH2, -A / 2, 0], [xH2, -A / 2, armZ], cm(armZ) ~ " cm arm base", [xH2 + 16, -A / 2, armZ / 2], NY, PZ);
            dimLine(context, reg, [xH2, -A / 2, armZ], [xH2, -A / 2, cropZ], cm(cropZ - armZ) ~ " cm arm base to string rail", [xH2 + 16, -A / 2, armZ + (cropZ - armZ) / 2], NY, PZ);
            ext(context, reg, [L + A, -A / 2, cropZ], [xH2 + 10, -A / 2, cropZ]);
            // stem spacing, along row A's string rail top
            dimLine(context, reg, [armX - 150, STEM_OFF, cropZ + A + 12], [armX + 75, STEM_OFF, cropZ + A + 12], "stems 7.5 cm apart", [armX - 37, STEM_OFF + 18, cropZ + A + 12], PZ, PX);
            // how far the tubes run out, on the floor between them
            dimLine(context, reg, [L, aisle, 1], [tubeX1, aisle, 1], "tubes run " ~ cm(tubeX1 - L) ~ " cm out (each tube " ~ cm(tubeX1 - tubeX0) ~ " cm)", [L + (tubeX1 - L) / 2, aisle - 20, 1], PZ, PX);
        }

        // ---------- size reference ----------
        setOff(reg, [0, 0, 0]);
        var r0 = reg[];
        r0.lift = 0;
        reg[] = r0;
        spherePart(context, reg, [-300, -350, 110], 110, "Size reference | football (size 5, 220 mm)", color(0.97, 0.97, 0.97));

        // ---------- cut plan: the 8 bars, pieces in cutting order, hacksaw cuts in red ----------
        if (definition.showCutPlan)
        {
            const bars = [["P1", POST, "T1", TIE], ["P2", POST, "T2", TIE], ["P3", POST, "F1", TIE], ["P4", POST, "F2", TIE],
                    ["R1", RAIL, "S1", SLEEPER], ["R2", RAIL, "S2", SLEEPER], ["R3", RAIL, "spare", SLEEPER], ["R4", RAIL, "spare", SLEEPER]];
            const what = { "P1" : "post", "P2" : "post", "P3" : "post", "P4" : "post", "T1" : "top tie", "T2" : "top tie",
                    "F1" : "floor tie", "F2" : "floor tie", "R1" : "string rail A", "R2" : "string rail B", "R3" : "floor rail A",
                    "R4" : "floor rail B", "S1" : "sleeper", "S2" : "sleeper", "spare" : "spare" };
            var y = -700;
            floorText(context, reg, "CUT PLAN - 8 bars of 30x30 x 1 m. Measure from the factory end, cut on the far side of the line.", [-1100, y + 80, 0], 22, 1900, dark);
            for (var b = 0; b < 8; b += 1)
            {
                const p = bars[b];
                const x0 = -1100;
                const c1 = p[1];
                const c2 = p[3] == TIE ? c1 + KERF + TIE : BAR;
                boxPart(context, reg, [x0, y - A / 2, 0], [x0 + c1, y + A / 2, A], "CUT PLAN | bar " ~ (b + 1) ~ " | " ~ p[0] ~ " " ~ what[p[0]] ~ " " ~ c1 ~ " mm", color(0.95, 0.80, 0.45));
                boxPart(context, reg, [x0 + c1, y - A / 2 - 5, -1], [x0 + c1 + KERF, y + A / 2 + 5, A + 6], "CUT PLAN | cut at " ~ c1 ~ " mm", color(0.9, 0.1, 0.1));
                boxPart(context, reg, [x0 + c1 + KERF, y - A / 2, 0], [x0 + c2, y + A / 2, A], "CUT PLAN | bar " ~ (b + 1) ~ " | " ~ p[2] ~ " " ~ what[p[2]] ~ " " ~ round(c2 - c1 - KERF) ~ " mm",
                        p[2] == "spare" ? color(0.75, 0.75, 0.75) : color(0.70, 0.88, 0.55));
                if (c2 < BAR)
                {
                    boxPart(context, reg, [x0 + c2, y - A / 2 - 5, -1], [x0 + c2 + KERF, y + A / 2 + 5, A + 6], "CUT PLAN | cut at " ~ c2 ~ " mm", color(0.9, 0.1, 0.1));
                    boxPart(context, reg, [x0 + c2 + KERF, y - A / 2, 0], [x0 + BAR, y + A / 2, A], "CUT PLAN | scrap " ~ round(BAR - c2 - KERF) ~ " mm", color(0.75, 0.75, 0.75));
                }
                floorText(context, reg, "BAR " ~ (b + 1) ~ ":  " ~ p[0] ~ " " ~ what[p[0]] ~ " " ~ c1 ~ "  |  cut at " ~ c1 ~ (c2 < BAR ? " and " ~ c2 : "") ~ "  |  " ~ p[2] ~ " " ~ what[p[2]] ~ " " ~ round(c2 - c1 - KERF),
                        [x0 + BAR + 30, y - 8, 0], 16, 900, dark);
                y -= 70;
            }
        }

        setVariable(context, "rigInfo", { "armZ" : armZ + E + E, "aisle" : aisle, "armX" : [armX], "armYaw" : [90] });
    });

// ---------- parts ----------

// a 30x30 slot-8 profile between two corners, its four T-slots and centre bore cut along its long axis
function profile(context is Context, reg is box, code is string, what is string, p is array, q is array, col is Color, item is string)
{
    const lo = [min(p[0], q[0]), min(p[1], q[1]), min(p[2], q[2])];
    const hi = [max(p[0], q[0]), max(p[1], q[1]), max(p[2], q[2])];
    const d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    const ax = d[0] >= d[1] && d[0] >= d[2] ? 0 : (d[1] >= d[2] ? 1 : 2);
    const c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    const len = round(d[ax]);
    const pid = nextId(reg);
    fCuboid(context, pid, { "corner1" : v3mm(lo), "corner2" : v3mm(hi) });
    var tools = [];
    for (var t = 0; t < 3; t += 1)
    {
        if (t == ax)
            continue;
        const o = 3 - ax - t;                                  // the other cross axis
        for (var s in [-1, 1])
        {
            const face = c[t] + s * A / 2;
            for (var cut in [[face + s * 1, face - s * LIP, SLOT_W / 2], [face - s * LIP, face - s * CAV_D, CAV_W / 2]])
            {
                var a = [0, 0, 0];
                var b = [0, 0, 0];
                a[ax] = lo[ax] - 1;
                b[ax] = hi[ax] + 1;
                a[t] = cut[0];
                b[t] = cut[1];
                a[o] = c[o] - cut[2];
                b[o] = c[o] + cut[2];
                const tid = nextId(reg);
                fCuboid(context, tid, { "corner1" : v3mm([min(a[0], b[0]), min(a[1], b[1]), min(a[2], b[2])]),
                            "corner2" : v3mm([max(a[0], b[0]), max(a[1], b[1]), max(a[2], b[2])]) });
                tools = append(tools, qCreatedBy(tid, EntityType.BODY));
            }
        }
    }
    var e0 = c;
    var e1 = c;
    e0[ax] = lo[ax] - 1;
    e1[ax] = hi[ax] + 1;
    const hid = nextId(reg);
    fCylinder(context, hid, { "bottomCenter" : v3mm(e0), "topCenter" : v3mm(e1), "radius" : CORE_R * millimeter });
    tools = append(tools, qCreatedBy(hid, EntityType.BODY));
    opBoolean(context, nextId(reg), { "tools" : qUnion(tools), "targets" : qCreatedBy(pid, EntityType.BODY), "operationType" : BooleanOperationType.SUBTRACTION });
    finish(context, reg, pid, code ~ " | " ~ what ~ " | cut " ~ len ~ " mm | " ~ item, col);
}

// L corner bracket in the inside corner at c: leg 1 runs along u lying on the face whose normal is v, leg 2 runs
// along v lying on the face whose normal is u; it is BR_W wide along axis w (0 x, 1 y, 2 z). Two button heads.
function bracket(context is Context, reg is box, c is array, u is array, v is array, w is number, off is array, name is string, col is Color)
{
    setOff(reg, off);
    for (var leg = 0; leg < 2; leg += 1)
    {
        const along = leg == 0 ? u : v;
        const thick = leg == 0 ? v : u;
        var a = [0, 0, 0];
        var b = [0, 0, 0];
        for (var i = 0; i < 3; i += 1)
        {
            a[i] = c[i];
            b[i] = c[i] + along[i] * BR_LEG + thick[i] * BR_T;
        }
        a[w] = c[w] - BR_W / 2;
        b[w] = c[w] + BR_W / 2;
        boxPart(context, reg, a, b, name, col);
        var h0 = [0, 0, 0];
        var h1 = [0, 0, 0];
        for (var i = 0; i < 3; i += 1)
        {
            h0[i] = c[i] + along[i] * 17 + thick[i] * BR_T;
            h1[i] = c[i] + along[i] * 17 + thick[i] * (BR_T + 3.3);
        }
        cylPart(context, reg, h0, h1, 5.25, "M6x12 button head (comes with the bracket set)", color(0.1, 0.1, 0.12));
    }
    // gusset between the legs
    var g0 = [0, 0, 0];
    var g1 = [0, 0, 0];
    for (var i = 0; i < 3; i += 1)
    {
        g0[i] = c[i] + (u[i] + v[i]) * BR_T;
        g1[i] = c[i] + (u[i] + v[i]) * (BR_T + 10);
    }
    g0[w] = c[w] - 1.5;
    g1[w] = c[w] + 1.5;
    boxPart(context, reg, g0, g1, name, col);
}

// conduit as a hollow tube with a 12 mm access hole on top and a 6.5 mm hole underneath at each fixing
function hollowTube(context is Context, reg is box, code is string, p is array, q is array, holesX is array, col is Color)
{
    const pid = nextId(reg);
    fCylinder(context, pid, { "bottomCenter" : v3mm(p), "topCenter" : v3mm(q), "radius" : TUBE_R * millimeter });
    var tools = [];
    const iid = nextId(reg);
    fCylinder(context, iid, { "bottomCenter" : v3mm([p[0] - 1, p[1], p[2]]), "topCenter" : v3mm([q[0] + 1, q[1], q[2]]), "radius" : TUBE_IN * millimeter });
    tools = append(tools, qCreatedBy(iid, EntityType.BODY));
    for (var hx in holesX)
    {
        const a = nextId(reg);
        fCylinder(context, a, { "bottomCenter" : v3mm([hx, p[1], p[2]]), "topCenter" : v3mm([hx, p[1], p[2] + TUBE_R + 1]), "radius" : 6 * millimeter });
        const b = nextId(reg);
        fCylinder(context, b, { "bottomCenter" : v3mm([hx, p[1], p[2] - TUBE_R - 1]), "topCenter" : v3mm([hx, p[1], p[2]]), "radius" : 3.25 * millimeter });
        tools = append(tools, qCreatedBy(a, EntityType.BODY));
        tools = append(tools, qCreatedBy(b, EntityType.BODY));
    }
    opBoolean(context, nextId(reg), { "tools" : qUnion(tools), "targets" : qCreatedBy(pid, EntityType.BODY), "operationType" : BooleanOperationType.SUBTRACTION });
    finish(context, reg, pid, code ~ " | rail tube (heating pipe stand-in) | cut " ~ round(q[0] - p[0]) ~ " mm | Gamma B461108 conduit 19 mm", col);
}

// ---------- text ----------

function makeText(context is Context, reg is box, txt is string, at is array, n is Vector, xd is Vector, h is number, maxW is number, depth is number) returns Query
{
    const sid = nextId(reg);
    const sk = newSketchOnPlane(context, sid, { "sketchPlane" : plane(vector(0, 0, 0) * meter, vector(0, 0, 1), vector(1, 0, 0)) });
    skText(sk, "t", { "text" : txt, "fontName" : FONT, "corner" : vector(0, 0) * millimeter, "secondCorner" : vector(1, 1) * millimeter });
    skSolve(sk);
    const regs = qSketchRegion(sid, true);
    const bb = evBox3d(context, { "topology" : regs });
    const bw = (bb.maxCorner[0] - bb.minCorner[0]) / millimeter;
    const bh = (bb.maxCorner[1] - bb.minCorner[1]) / millimeter;
    const s = min(h / bh, maxW / bw);
    const eid = nextId(reg);
    opExtrude(context, eid, { "entities" : regs, "direction" : vector(0, 0, 1), "endBound" : BoundingType.BLIND, "endDepth" : depth / s * millimeter });
    const cx = (bb.maxCorner[0] + bb.minCorner[0]) / 2;
    const cy = (bb.maxCorner[1] + bb.minCorner[1]) / 2;
    const toFace = toWorld(coordSystem(v3mm(at), xd, n));
    opTransform(context, nextId(reg), { "bodies" : qCreatedBy(eid, EntityType.BODY),
                "transform" : toFace * scaleUniformly(s) * transform(vector(-cx, -cy, 0 * meter)) });
    opDeleteBodies(context, nextId(reg), { "entities" : qCreatedBy(sid, EntityType.BODY) });
    return qCreatedBy(eid, EntityType.BODY);
}

// a label lying on the floor: dark letters on a thin white tag, left end at leftAt
function floorText(context is Context, reg is box, txt is string, leftAt is array, h is number, maxW is number, col is Color)
{
    const g = makeText(context, reg, txt, [0, 0, 0], vector(0, 0, 1), vector(1, 0, 0), h, maxW, 1.0);
    const bb = evBox3d(context, { "topology" : g });
    const w = (bb.maxCorner[0] - bb.minCorner[0]) / millimeter;
    opTransform(context, nextId(reg), { "bodies" : g, "transform" : transform(v3mm([leftAt[0] + w / 2, leftAt[1], leftAt[2]])) });
    setProperty(context, { "entities" : qOwnedByBody(g, EntityType.FACE), "propertyType" : PropertyType.APPEARANCE, "value" : col });
    const pad = 0.25 * h;
    const tag = nextId(reg);
    fCuboid(context, tag, { "corner1" : v3mm([leftAt[0] - pad, leftAt[1] + bb.minCorner[1] / millimeter - pad, leftAt[2] - 0.2]),
                "corner2" : v3mm([leftAt[0] + w + pad, leftAt[1] + bb.maxCorner[1] / millimeter + pad, leftAt[2] + 0.5]) });
    opBoolean(context, nextId(reg), { "tools" : qUnion([qCreatedBy(tag, EntityType.BODY), g]), "operationType" : BooleanOperationType.UNION });
    const q = qCreatedBy(tag, EntityType.BODY);
    setProperty(context, { "entities" : q, "propertyType" : PropertyType.NAME, "value" : "CUT PLAN | label: " ~ txt });
    setProperty(context, { "entities" : q, "propertyType" : PropertyType.APPEARANCE, "value" : color(0.98, 0.98, 0.96) });
}

// ---------- labels and dimension lines ----------

const DIM_COL = color(0.10, 0.35, 0.85);

// a sticker: dark letters on a white plate lying on a face (centre `at`, outward normal n, text along xd), moved
// with the current explode offset so it stays on its piece
function sticker(context is Context, reg is box, txt is string, at is array, n is array, xd is array, h is number, maxW is number)
{
    label(context, reg, txt, at, n, xd, h, maxW, color(0.1, 0.1, 0.12), color(0.98, 0.98, 0.96), "LABEL | ");
}

function label(context is Context, reg is box, txt is string, at is array, n is array, xd is array, h is number, maxW is number, ink is Color, paper is Color, prefix is string)
{
    const base = [at[0] + n[0] * 0.6, at[1] + n[1] * 0.6, at[2] + n[2] * 0.6];
    const g = makeText(context, reg, txt, base, vector(n[0], n[1], n[2]), vector(xd[0], xd[1], xd[2]), h, maxW, 0.8);
    setProperty(context, { "entities" : qOwnedByBody(g, EntityType.FACE), "propertyType" : PropertyType.APPEARANCE, "value" : ink });
    const bb = evBox3d(context, { "topology" : g });
    const pad = 0.3 * h;
    var lo = [0, 0, 0];
    var hi = [0, 0, 0];
    for (var i = 0; i < 3; i += 1)
    {
        if (n[i] != 0)
        {
            lo[i] = min(at[i] + n[i] * 0.1, at[i] + n[i] * 0.6);
            hi[i] = max(at[i] + n[i] * 0.1, at[i] + n[i] * 0.6);
        }
        else
        {
            lo[i] = bb.minCorner[i] / millimeter - pad;
            hi[i] = bb.maxCorner[i] / millimeter + pad;
        }
    }
    const pid = nextId(reg);
    fCuboid(context, pid, { "corner1" : v3mm(lo), "corner2" : v3mm(hi) });
    opBoolean(context, nextId(reg), { "tools" : qUnion([qCreatedBy(pid, EntityType.BODY), g]), "operationType" : BooleanOperationType.UNION });
    finish(context, reg, pid, prefix ~ txt, paper);
}

// a blue dimension line from p to q with arrowheads, and its text at `at` (plane normal n, text along xd)
function dimLine(context is Context, reg is box, p is array, q is array, txt is string, at is array, n is array, xd is array)
{
    const P0 = v3mm(p);
    const Q0 = v3mm(q);
    const u = normalize(Q0 - P0);
    const ah = 14 * millimeter;
    const lid = nextId(reg);
    fCylinder(context, lid, { "bottomCenter" : P0 + u * ah, "topCenter" : Q0 - u * ah, "radius" : 1.1 * millimeter });
    finish(context, reg, lid, "DIM | " ~ txt, DIM_COL);
    const a1 = nextId(reg);
    fCone(context, a1, { "bottomCenter" : P0 + u * ah, "topCenter" : P0, "bottomRadius" : 4 * millimeter, "topRadius" : 0.2 * millimeter });
    finish(context, reg, a1, "DIM | arrow", DIM_COL);
    const a2 = nextId(reg);
    fCone(context, a2, { "bottomCenter" : Q0 - u * ah, "topCenter" : Q0, "bottomRadius" : 4 * millimeter, "topRadius" : 0.2 * millimeter });
    finish(context, reg, a2, "DIM | arrow", DIM_COL);
    label(context, reg, txt, at, n, xd, 15, 2000, DIM_COL, color(1, 1, 1), "DIM | ");
}

// a thin extension line
function ext(context is Context, reg is box, p is array, q is array)
{
    const pid = nextId(reg);
    fCylinder(context, pid, { "bottomCenter" : v3mm(p), "topCenter" : v3mm(q), "radius" : 0.5 * millimeter });
    finish(context, reg, pid, "DIM | extension line", color(0.45, 0.6, 0.9));
}

// mm -> cm text with at most one decimal: 610 -> "61", 188.5 -> "18.9", 375 -> "37.5"
function cm(mm is number) returns string
{
    const t = round(mm);
    const whole = floor(t / 10);
    const tenth = t - whole * 10;
    return tenth == 0 ? ("" ~ whole) : (whole ~ "." ~ tenth);
}

// ---------- helpers ----------

function setOff(reg is box, off is array)
{
    var r = reg[];
    r.off = off;
    reg[] = r;
}

// halfway between two member offsets, plus `push` along nothing (kept for symmetry of calls)
function mid(a is array, b is array, push is number) returns array
{
    return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
}

function nextId(reg is box) returns Id
{
    var r = reg[];
    r.n = r.n + 1;
    reg[] = r;
    return r.base + ("p" ~ r.n);
}

function v3mm(p is array) returns Vector
{
    return vector(p[0], p[1], p[2]) * millimeter;
}

// name + colour a body, then move it by the current explode offset (and the explode lift)
function finish(context is Context, reg is box, pid is Id, name is string, col is Color)
{
    const q = qCreatedBy(pid, EntityType.BODY);
    setProperty(context, { "entities" : q, "propertyType" : PropertyType.NAME, "value" : name });
    setProperty(context, { "entities" : q, "propertyType" : PropertyType.APPEARANCE, "value" : col });
    const o = reg[].off;
    const lift = reg[].lift;
    if (o[0] != 0 || o[1] != 0 || o[2] + lift != 0)
        opTransform(context, nextId(reg), { "bodies" : q, "transform" : transform(v3mm([o[0], o[1], o[2] + lift])) });
}

function boxPart(context is Context, reg is box, p is array, q is array, name is string, col is Color)
{
    const pid = nextId(reg);
    fCuboid(context, pid, {
                "corner1" : v3mm([min(p[0], q[0]), min(p[1], q[1]), min(p[2], q[2])]),
                "corner2" : v3mm([max(p[0], q[0]), max(p[1], q[1]), max(p[2], q[2])]) });
    finish(context, reg, pid, name, col);
}

function cylPart(context is Context, reg is box, p is array, q is array, r is number, name is string, col is Color)
{
    const pid = nextId(reg);
    fCylinder(context, pid, { "bottomCenter" : v3mm(p), "topCenter" : v3mm(q), "radius" : r * millimeter });
    finish(context, reg, pid, name, col);
}

function spherePart(context is Context, reg is box, c is array, r is number, name is string, col is Color)
{
    const pid = nextId(reg);
    opSphere(context, pid, { "center" : v3mm(c), "radius" : r * millimeter });
    finish(context, reg, pid, name, col);
}
