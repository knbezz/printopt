# Design notes

## Build progress
Build order for v1 (a proposal; the order can change):
1. **Foundation — done.** Python environment, STEP import, face and feature detection (holes, flats, fillets; split holes and holes through two arms count as one hole), 3D view with hover highlight and click selection, part info (size, volume, PLA weight, P1S build-volume check). Sample parts: bracket, clevis.
2. **Setup tools — done.** Supports (fixed face, bolted hole; rests against since 6d) and loads (force, bolt load, torque) on selected features, drawn as colors and arrows in the 3D view; load cases with constant-load and shock options; safety factor; smooth faces; manual keep-in; "Z is up" or "Y is up"; a checklist of what's missing; project files (`.printopt`). Sample project: `samples/bracket.printopt`. Choices made while building it:
   - Safety factors multiply: constant load ×1.5, shock ×2. With the default 2, a constant load gets 3 and a shock load 4.
   - Supports, smooth faces and keep-in are shared by all load cases; each case has its own loads.
   - The project file is JSON. It stores the path to the STEP file and finds the faces again by kind, size and position, so a re-exported STEP still opens. Changed or missing faces are reported, and their items are dropped.
   - Not built yet: the tool-access room above bolt holes (it's saved as a setting and used from step 4). Undo came later, as 8.
3. **Analysis — done.** The part becomes voxels, each load case is solved on the CPU (matrix-free), and the stresses are checked against along-layer and across-layer strength for the chosen print direction. Results: a safety factor per load case, the weakest spot and how it would break, and a color map. Choices made while building it:
   - **Voxels:** how full each edge voxel is gets measured with rays (16 per voxel column), so the part's volume comes out within 1%. Partly full voxels are made softer in proportion, so the edges carry their fair share of the load. Bits that no support holds are left out, with a note.
   - **Detail:** Draft (about 60,000 voxels, a few seconds on the bracket) or Fine (about 300,000, about 20 s). Draft under-reads sharp peaks such as small fillets: the bracket's knock case reads 6.1× at Draft but 4.6× at Fine. Use Fine for the final check. Since 6e, Find best direction always uses Fine, and Fine runs Draft first to compare.
   - **Solver:** brick elements with extra bending modes (so thin walls don't come out too stiff), and a multigrid conjugate-gradient solver that never builds the full equation table. It can be stopped. A setup that lets the part move or spin freely is reported instead of solved.
   - **Stiffness:** the same in every direction, 2340 MPa as printed (2680 MPa from the sheet until 6c); Poisson's ratio 0.35 is assumed (not on the sheet).
   - **Strength along the layers:** von Mises stress against 34 MPa as printed (the sheet's 39 MPa until 6c).
   - **Strength across the layers:** pull-apart strength 30 MPa as printed (until 6c, a guessed 70% of the sheet's 35 MPa: 24.5 MPa). Sliding strength isn't in any open test: estimated as 30 / √3 = 17.3 MPa (14.1 MPa until 6c). Pulling and sliding combine (square root of the sum of squares), so a spot that's both pulled and sheared fails sooner. Pushing layers together doesn't count against them. Where the numbers come from: see Material below.
   - **Supports:** a fixed face holds its whole face. A bolted hole holds its wall plus a washer ring (out to 0.9× the hole's diameter) on both ends; since 6d, only the ring under the bolt head when it's bolted to a face the part rests against. Supports are perfectly rigid in the model, so stress right at their edges is unreliable: voxels within 1 mm of a held spot are left out of the check and drawn gray.
   - **Color map:** "Strength used", 0–100% on a light-to-dark blue scale, where 100% is just at the required safety factor. Above 100% is red ("too weak"), held areas gray. The colors were checked for color-blind readers. Hovering shows the exact number.
   - Changing the print direction, safety factor or the constant/shock options re-checks the result instantly. Changing supports, loads or detail marks the result out of date.
   - The print direction and detail level are saved in the project. "Lay selected face on the bed" picks the direction from a flat face.
   - Not built yet: the gmsh check on the final shape (after v1). Different stiffness across the layers turned out not to be needed (6c).
4. **Optimizer — done.** Topology optimization on the voxel grid, for every load case at once, coarse to fine, with a live preview. An Optimize tab with two goals: "Lightest that holds" (least plastic while every load case keeps its safety factor) and "Strongest for a weight" (the user picks how much plastic to keep, shown in grams). Choices made while building it:
   - **Method:** a density per voxel with SIMP (stiffness ~ density³), a density filter (radius 1.6 mm, or two voxels if that's more) and a projection that pushes densities to solid or empty, sharper as it goes. Steps by MMA (`mma.py`, Svanberg's method with one constraint). The strength measure is the analysis's own (along the layers, layers pulled apart, layers sliding), with stress counted as density^0.5 times the solid stress so empty voxels don't count, combined over all voxels and load cases into a smooth peak (a P-norm, P = 10) that's rescaled each step to match the true peak. Slopes come from one extra solve per load case.
   - **Both goals are the same problem:** the lowest peak for a budget of plastic. For "lightest" the budget shrinks while the weakest spot uses under 100% and grows while it uses more, by at most 5% a step. Asking for the least plastic under a strength limit directly was tried first and wasn't steady: on the finer voxels the weakest spot ran away to over 3000% while it kept cutting elsewhere.
   - **Coarse to fine:** about 8,000 voxels first, then Draft (60,000) or Fine (60,000, then 300,000). A finer stage starts from the coarser one's smoothed densities. A stage moves on when the result stops changing.
   - **Keep-in (automatic):** 2 mm under every loaded and held face, a ring as wide as the bolt around bolt holes (held or loaded; out to 1.5× the hole's diameter from its axis), 2 mm under smooth faces, the set thickness under manual keep-in faces, and 2 mm on the face that sits on the bed.
   - **Final shape:** densities from 0.5 up are solid. Struts thinner than 1.6 mm get thickened and gaps under 1 mm filled (only where the voxels are small enough to show them), and bits no support holds are dropped. Then the analysis checks it in full. If "lightest" comes out too weak there, up to two repair rounds aim a little lower.
   - The check's numbers are more forgiving than the optimizer's own (it averages stress onto voxel corners, and the tidy-up adds a little), so "lightest" lands on the safe side. On the sample bracket at Draft: 81 s, keeps 69% of the plastic (16.8 g instead of 24.5 g), and the check says 87% used. Aiming a little higher to close that gap is a possible later tweak.
   - Weights are for printing solid, as the analysis assumes.
   - Any change to the setup, print direction, detail or goal marks the result out of date. Since step 5 it's saved in the project.
   - Tool access: the optimizer only carves, so the space above bolts stays as open as in the original. Keep-out starts to matter with room-to-grow blocks (after v1).
   - Also built for it: solver speed-ups for solving the same voxels over and over (Numba loops, `ElasticSolver.update_scale`, a faster coarse-grid factorization; Numba's cache lives in `%LOCALAPPDATA%\printopt\numba-cache`).
5. **Output — done.** The optimized voxels become a smooth surface, trimmed with the original part so everything that wasn't carved keeps its exact CAD faces. The finished shape is checked for thin spots and analyzed once more, exported as 3MF or STL on the P1S plate ("Export for printing…" on the Optimize tab), and saved in the project. Choices made while building it (`output.py`):
   - **Smooth surface:** the solid/empty voxels are copied a few voxels out past the part (so the surface lands outside it wherever the shape is solid), blurred by one voxel, sampled twice as finely, then drawn with VTK's flying edges (a fast marching cubes) and smoothed with Taubin smoothing (40 rounds; it smooths without shrinking). Simplifying to within 0.01 mm halves the triangles.
   - **Trim:** intersected with a finer mesh of the part's CAD faces (within 0.01 mm) with manifold3d. The result remembers which triangles are new (carved) and which are the part's own. Bits the smoothing cuts loose from every support are left out, with a note.
   - **Thin spots:** from each point of the carved surface, a ray goes in (1.6 mm) and one goes out (1 mm). A hit counts only if the surface it meets faces back within 30°, so places where the carved surface meets a CAD face at an angle aren't flagged. Patches under 2 mm² are ignored, and both sides of one wall or gap count as one spot. It warns below 90% of the limits (1.44 mm and 0.9 mm) and names the nearest faces. A warning only: nothing is changed.
   - **Check:** the finished shape is turned back into voxels on the same grid and analyzed in full; the repair rounds now use this check. The check itself changed: voxel corners are averaged weighted by how full each voxel is, and corners with less than half a voxel of plastic around them are skipped. Slivers of nearly empty voxels where the smooth surface cuts through gave false peaks (158% on the bracket).
   - **Colors on the finished shape:** evened out over about a voxel, since the smooth surface cuts across voxels and gave stair-stepped colors. The weakest spot and anything over 100% keep their own values, so the label and the red still match. The part's sharp edges stay sharp in the view.
   - **Export:** 3MF by default, STL optional. Turned so the print direction points up, lowest point on the bed, centered on the plate at (128, 128). Bigger than 256 mm: still written, with a warning. The 3MF is the plain core format (millimeters, one object named after the part); Bambu Studio's extras came with 6j. Files are written to a temporary name and then renamed, so a failed write never leaves half a file.
   - **Project file:** stores the optimized voxels (solid or empty, packed and compressed: about 2 KB for the bracket at Draft) and the run's details, not the mesh. Opening the project makes and checks the finished shape again in the background (a few seconds). If the STEP file changed since it was saved, the result is left out, with a note. A new result marks the project as unsaved.
   - On the sample bracket at Draft: 69 s, keeps 69% (16.9 g instead of 24.5 g); the finished shape is 13,635 mm³ (the voxels said 13,563) and the check says 89% used (Hanging weight) and 85% (Knock). Finishing takes about 1 s, the thin-spot check 0.15 s, and the 3MF is 0.4 MB (30,000 triangles).
   - Not built yet: thin spots are listed in the notes but not marked in the 3D view.
6. **The rest of v1.** Changed after 6a (2026-12-09): **v1 is layers-only.** It picks the print direction and checks how strong the part is as it is, without reshaping it. Most people want to know which way up to print a part and whether it'll hold, and that's much easier to make trustworthy than the optimizer. The optimizer (steps 4 and 5) is built and stays in the app as an experimental Optimize tab, but no more work goes into it until after v1 (see After v1 below). Changed again after 6b (2026-12-09): first make the print directions as right as they can be (6c–6g), then compare infill options (6i, moved up from after v1), then the Bambu Studio extras, which carry the infill picked (6j). No break tests at home (decided the same day): the material numbers come from published tests instead. The jobs, in this order:
   - **6a. Orientation search — done.** **Find best direction** on the Analysis tab checks about 200 print directions against one analysis and lists the best few; clicking one sets the print direction. Choices made while building it (`orientation.py`):
     - **Directions tried:** each flat face lying on the bed, the six sides, and 200 spread evenly around (a Fibonacci sphere), dropping any within 5° of one already in the list (204 on the bracket). It analyzes first if there are no current results.
     - **Strength:** the analysis's own check, done for many directions at once (`holds_in_directions`). It gives exactly the numbers a full check gives for each direction, in about 1 s for the bracket at Draft (10 s at Fine).
     - **Ruled out:** a smooth face hanging over past the overhang limit (more than 1% of its area, so the rims of curved faces don't count; lying on the bed is fine), or not fitting the printer even turned on the plate. The overhang limit is a new setting on the Analysis tab, **Overhangs up to**: 45° by default, 30–55° (55° is the PLA Basic sheet's max), saved in the project.
     - **Ranking:** anything within 10% of the strongest counts as just as strong. Among those: standing on a face first (at least 1 cm² flat on the bed, so not balanced on an edge), then the least support (within 1 cm² or 2% of the part's surface), then the lowest (within 25%), then the most flat on the bed. The rest follow by strength.
     - **The list:** up to 5, at least 20° apart, with no two that print the same (a symmetric part's mirror twin) and none that another suggestion beats on every count. Each row says what's on the bed, how strong, how much support and how tall. Nothing changes until a row is clicked. Changing loads, safety factors, smooth faces or the overhang limit marks the list out of date.
     - **Support area:** the part's surface leaning past the overhang limit, not counting the bed. A rough guide for ranking; the slicer decides the real supports.
     - **Long parts:** a part that only fits the plate corner to corner is now turned on the plate (in 0.5° steps), both when checking the fit and when exporting.
     - On the sample bracket only two show up: as modeled (+Z up), and lying on its side with the L shape on the bed (+Y up). Many directions tie at 4.6× there, because the weakest spot is the plastic itself, not the layers, so supports, height and the base decide.
     - Not built yet: optimizing the top 3 to compare (after v1, with the optimizer). The list isn't saved in the project; finding it again takes seconds.
   - **6b. Print tab — done.** The Analysis tab became the **Print** tab, with the whole layers-only job in one place: the print direction (Print with, Lay face on the bed, Find best direction), the strength check (Detail, Analyze, results), and a new **Export for printing…** that saves the part as it is, turned to the chosen print direction and placed like the optimized export (on the bed, in the middle of the plate, turned to fit). No separate new tab, since it would repeat the print direction and the results. The Optimize tab stays visible after it, labeled experimental (decided 2026-12-09). Choices made while building it:
     - **The exported part:** its CAD faces meshed finely (within 0.01 mm, as for trimming the optimized shape), closed, nothing changed (`output.part_as_is`). The bracket: 1,672 triangles, 19,734 mm³.
     - **The button sits under Analyze**, so it's in view without scrolling; what was exported shows on the line under it.
     - **Warnings with the export:** too weak printed this way (from the current results), or not analyzed with this setup yet. Both exports also say to set 100% infill in Bambu Studio, until the 3MF carries it (6j). Since 6i, the Print tab's says what to set for the walls and infill picked. Since 6j the 3MF carries them, and only an STL's note says what to set.
     - The Optimize tab's note about the print direction now names the direction in words (like "+Z up, tilted 30° toward −X") and points to the Print tab.
     - `--export` on the command line exports the part as it is, or the optimized shape with `--optimize`.
   - **6c. Material numbers from published tests — done.** No break tests at home (decided 2026-12-09), so the guessed numbers were replaced with ones from an independent test of PLA Basic on a P1S at Bambu Studio's defaults (see Material: As printed on a P1S). A physics simulation can't stand in for data: it needs these strengths as inputs, and simulating how layers fuse is research work that still needs test data to tune. Choices made:
     - **The numbers:** along the layers 34 MPa (was 39), layers pulled apart 30 MPa (was 24.5), sliding 30 / √3 = 17.3 MPa (was 14.1), stiffness 2340 MPa in every direction (was 2680). Rounded from the test's means; the safety factor covers the scatter.
     - **In the code:** `materials.py` keeps the data sheet's values for reference and adds the as-printed ones (`printed_modulus`, `printed_along`, `printed_apart`, with their source), which the analysis and the optimizer use. The old 70% guess (`layer_bond`) is gone.
     - **What changed on the bracket:** upright it holds 4.0× instead of 4.6× (the weakest spot breaks along the layers, next to a bolt). Lying on its back it holds 3.2× (layers pulled apart), about 20% under upright instead of more. Find best direction still suggests the same two directions.
     - The check stays on pull-test strengths, so bent parts likely hold more than it says (the sheet: 76 MPa bending vs 39 MPa pulling, along the layers): on the safe side.
     - Tests that had the old numbers or their effects written in were updated. The optimizer's quick "strongest for a weight" test now checks the share its voxels keep: on its coarse voxels, smoothing now cuts a thin link and drops a piece from the finished shape (with a note). The optimizer itself wasn't changed.
   - **6d. Mounts that act like real ones — done.** A new support, **Rests against**, and bolts that clamp the part to it instead of holding the hole and washer rings rigidly. Before, the bracket hung off its bolts, so its weakest spot sat right next to one and many directions tied there. Choices made while building it:
     - **Rests against:** any faces. Where the part presses on them it's held, without sliding (friction and the bolts' clamp usually see to that). Where it would pull away, it lets go. A part that lifts off everything, with nothing else holding it, gets an error saying so.
     - **Finding where it presses** (`analysis._solve_resting`): each load case is solved in rounds. It starts held all over, then lets go of the corners the face would have to pull, and holds again any that sink into the mount by more than 1% of the part's biggest movement (smaller sinking comes and goes with the corners around it, and chasing it went round in circles by a bolt hole). It's settled once the face pulls with under 2% of what it pushes with in all: on the bracket the strength check doesn't change after that. At most 12 rounds, with a note if it doesn't settle. The rounds are solved loosely and only the last one exactly. Doubling a load doesn't change where it presses, so "holds N×" still works.
     - **Re-holding the corners** (`ElasticSolver.update_fixed`): rebuilding the solver every round cost about half a solve, so it keeps its grids and only redoes the coarse voxels around the corners that changed. That, plus solving the rounds loosely, brought Fine on the bracket from 42 s down to 28 s.
     - **Bolts** (`project.bolt_hold`): a bolted hole with one end on a face the part rests against clamps the part there. Only the ring under the bolt head at the other end is held, and the hole wall is free, since a bolt has some room in its hole. If that end is closed (a blind hole, say with a threaded insert), the bolt grips the wall instead. With neither end on such a face, the hole is held rigidly as before, and a gray tip at the bottom of the Setup panel suggests marking the face the part sits against.
     - **On the Print tab,** each case's details say how much of the face it rests against the part presses on. The face is drawn gray like other supports, all of it: where it lifts off isn't shown yet.
     - **The optimizer** treats a face it rests against as fixed; its check of the finished shape uses the real thing.
     - **The sample project:** the underside of the bracket's base now rests against its mount.
     - **What changed on the bracket**, at Draft: the hanging weight holds 26.5× instead of 4.0× (pressed onto the mount instead of hanging off the bolts; the weakest spot is now the M6 hole it hangs from). The knock holds 10.7× printed upright (layers sliding at the fillet) and 14.5× on its side, instead of 8.0× both ways: the print direction matters now. Knocked backward, the bracket tips onto the back edge of its base and the bolts hold the front down: it presses on about 4% of the underside (2% at Fine), along the back edge and in a strip just past the bolts, and lifts off everywhere else. At Fine: 25.3×, and 11.1× upright vs 14.5× on its side.
     - **Find best direction** on the bracket now puts it on its side (+Y up, 14×) first. Upright (11×) drops out of the top 5: the other four are tilted onto an edge or a corner (13–14×), since they're about as strong and the support guess barely counts what it takes to keep a part standing on an edge. See 6f.
     - **Speed** on the bracket: Draft 2.3 s → 5 s, Fine 11 s → 28 s.
     - Not built yet: showing where it lifts off in the 3D view, sliding where friction can't hold it, and bolt tightening (preload), which keeps more of a part pressed onto its mount than this model does.
   - **6e. Always search at Fine — done.** Find best direction always uses a Fine analysis, since Draft can miss the stress peaks at small fillets and sharp corners. One Fine analysis covers every direction: the stresses don't depend on the print direction, only the check does. Choices made while building it:
     - **The search** analyzes at Fine unless the results are already current at Fine. When it's done, the Detail setting shows Fine too, so the results and the suggestions always match (the project counts as changed, and an optimized shape made at Draft goes out of date, as with any change of detail). Analyze still follows the Detail setting, so Draft stays for quick tries while setting up.
     - **Draft first** (`analysis.UNSETTLED`): every Fine analysis runs Draft first, unless there's a current Draft analysis of the setup to reuse, and each case's details say what Draft read. Within 10%: the voxels are small enough. Fine more than 10% lower: in orange, the weakest spot is probably a sharp or tight corner the voxels can't follow, so the real number could be lower still, and a bigger fillet there helps. Fine higher: it says Fine is the more exact.
     - **Export** notes when the part was only checked at Draft, and when the Fine number hasn't settled.
     - **Speed:** on the bracket about 42 s from scratch (Draft 5 s, Fine 28 s, checking the directions 9 s), on the clevis 35 s. Fast enough, so the coarse-to-fine trick (finding where it presses on the mount at Draft first) wasn't needed.
     - **On the samples** Fine reads at most 6% lower than Draft, so nothing's flagged: the bracket's knock is 11.1× at Fine vs 10.7× at Draft. A copy of the bracket without its R4 fillet shows what the check is for: its knock reads 10.8× at Draft but 7.0× at Fine, and gets flagged. Draft alone would have called it as strong as the filleted one.
     - Also: a case that lifts off all of the face it rests against says so (seen on the clevis pulled up by its pin: only its bolt holds it).
   - **6f. A smarter support guess — done.** Short bridges and holes lying sideways stop counting as needing supports, and directions balanced on an edge or a corner drop out of the list unless they're clearly stronger (since 6d, four of the bracket's five suggestions stood on an edge, and three of the clevis's). Choices made while building it:
     - **Bridges** (`orientation._bridged`): on a grid of voxels of its own (0.4 mm on the bracket, 0.3 mm on the clevis), each overhanging spot looks level along four lines, 45° apart, for walls on both sides less than 30 mm apart (the PLA Basic sheet's longest bridge, now `Material.max_bridge_mm`). Three checks keep it honest:
       - The walls must stand on something: solid below them, leaning no more than the overhang limit, or the bed. Otherwise the overhang is meeting itself, like a shelf tilted down away from its wall, which still counts in full.
       - The ceiling must reach from wall to wall at the overhang's height. Ledges reaching toward each other with a slot between them still count. So does a ceiling sloping up to a wall: tilted along its span, a bridge grows out from the low wall layer by layer, so it's an overhang (tilted across its span, each layer still reaches from wall to wall).
       - Over a hole the ceiling closes a little higher up, with the hole's sides leaning in over the gap, and that's allowed. So a hole lying sideways counts by the stretch of its top that leans past the overhang limit: about 70% of its width at 45°. Holes up to about 40 mm need no supports; a 50 mm one does. Telling the far side of a hole from a wall needs some slack on the voxels (`orientation.CLEAR_WALL`).
     - **Smooth faces** still mustn't overhang at all, bridges included: a bridge's underside comes out rough.
     - **Balanced on an edge or a corner** (`orientation.BALANCED`): only suggested if it holds at least 25% more than the best way the part stands on a face, and then its row says it needs a brim and supports to stay up. When one is left out despite being clearly stronger (beyond the 10% that counts as just as strong), the note under the list says by how much.
     - **On the bracket,** upright and on its side, the only overhangs were the tops of its holes (0.2–0.7 cm²): now no supports either way. The list is on its side (14×), on its back (11×) and upright (11×), all standing on a face with no supports. That's three rows: the mirror twin and the upside-down ways are beaten on every count by one already listed.
     - **On the clevis:** upright and on its side (6.9×) with no supports, then lying with an arm sticking out (6.1×, 8.5 cm²). Upside down on its arms, the 24 mm bridge between them no longer counts: 7.6 → 1.3 cm². What's left is the strip across the mounting hole, where the bridge lines end at the hole's edge.
     - **Speed:** finding the bridges adds 1.5–2.5 s to a search, which now takes about 11 s at Fine.
     - Not built yet: how tall supports would be, whether they'd stand on the part itself (and leave marks), and what keeping a part balanced on an edge takes. Bambu Studio's own support settings decide what really gets supports (its Max bridge length, under Support): 6j left them alone.
   - **6g. Layer lines on the part — done.** Lines around the part in the 3D view where the layers meet, so it's clear how they run in the chosen direction and why one way is stronger. Choices made while building it:
     - **Every few layers:** real layers (0.2 mm, Bambu's standard profile and what the material numbers are for: `infill.LAYER_HEIGHT` since 6i) are too close together to tell apart on screen. The lines are a round number apart (0.2, 0.4, 1, 2, 5 mm…), with at most 60 along the part's longest side, and the same whichever way it's printed, so the directions compare. On the bracket: every 1 mm (every 5th layer), 39–59 lines. A note in the corner of the 3D view says so.
     - **Where:** cut from the part's own triangles at each seam (`overlays.layer_lines`, NumPy, about 1.5 ms on the bracket), so they follow a new direction at once, with no new analysis. Each is drawn 0.01 mm under its seam, so a flat face right at a seam (like the bracket's base, 5 mm up) isn't cut along its own plane. None at the top face.
     - **Colors:** see-through (45%), black over light colors and white over dark ones (`viewer.line_shades`), so they darken or lighten whatever's under them, in light or in shadow: light blues, dark blues, red, gray, the setup colors and a selected face. Lines in a color of their own vanished wherever the face's shading matched them: VTK lights lines as if they faced the camera, whatever normals they're given.
     - **On the Print tab only**, with a **Layer lines** checkbox under Print with (on by default, not saved in the project). Not on the Setup tab, where the setup colors matter, or on Optimize.
     - **The weakest spot's label** also says how it would break there: "Weakest spot: 37% used (layers sliding)", "(layers pulled apart)" or "(plastic breaking)".
     - Not built yet: an arrow showing which way the stress pulls at the weakest spot. Maybe later, if the lines alone don't make it clear.
   - ~~**6h. Check it on a real part**~~ (print the bracket upright and lying on its back, break both, compare with the tool): dropped with the break tests (2026-12-09).
   - **6i. Compare infill options — done** (moved up from after v1). **Compare walls and infill** on the Print tab analyzes the part with four options, printed in the direction set, and lists each one's strength, weight and a rough print time, with the lightest that holds in bold. Clicking one picks it: Analyze, the colors and the export then use it. Choices made while building it:
     - **The options:** 2 walls + 15% (Bambu Studio's default, its "0.20mm Standard" profile), 4 walls + 15%, 6 walls + 25% (like Bambu's "0.20mm Strength" preset, which uses grid infill) and solid. All gyroid, which is about as strong every way; 6j sets it in the 3MF. Your own came later, as 8.
     - **What's solid** (`infill.plan_prints`): each 0.2 mm layer is cut at its middle into squares a quarter of a Fine voxel wide (0.1 mm on the bracket). Walls are the squares closer to the layer's outline than the walls reach: a 0.42 mm outer wall, then 0.45 mm inner walls, each overlapping the one before by the rounded sides of the lines (0.04 mm). 2 walls reach 0.83 mm, 4 walls 1.64 mm, 6 walls 2.46 mm. Solid layers are the squares with open space less than 5 layers above them (1 mm) or 3 below (0.6 mm), like Bambu Studio's top and bottom shell layers. Each voxel gets its share of solid plastic. A 20 × 20 × 10 mm box with 2 walls comes out 28.9% solid (29.3% by hand: the squares round the walls to 0.8 mm).
     - **The infill:** gyroid at density d is d^1.5 as stiff and as strong as solid plastic (`infill.INFILL_EXPONENT`), from published tests of PLA Basic on a P1S (see Material: Infill). At 15% that's 5.8%. No test of infill pulled across its layers was found: it's assumed to scale the same way there.
     - **The analysis:** each voxel is as stiff as its mix of solid plastic and infill, so the walls carry more of the load. The infill is as much weaker as it's softer, so it breaks at the same stretch as solid plastic and the layer-aware check doesn't change. Where the weakest spot is mostly infill it says "infill breaking": that's inside the part, under the walls, so the label in the 3D view says "infill breaking inside" and the details say the colors on the surface don't show it. The walls follow the layers, so with walls and infill the print direction is part of the analysis: turning the part needs a new Analyze. No Draft first: Draft's voxels (0.8 mm on the bracket) are too big for the walls.
     - **Weight:** the part's volume × (solid share + the rest × the infill density) × 1.24 g/cm³.
     - **Print time** (rough): the length of each kind of line in each layer, from the areas of its walls, solid layers and infill, at Bambu Studio's speeds for the P1S (outer wall 200 mm/s, inner walls 300, infill 270, solid infill 250, top surface 200, first layer 50 and 105), slowed to what PLA Basic can melt (21 mm³/s), with time to speed up and slow down on each line. Two guesses: gyroid counts 30% slower (it curves), and each layer change takes 0.8 s. Each layer takes at least 4 s (PLA Basic's cooling time). Printing only, no heating up. Not checked against Bambu Studio's estimate yet.
     - **The Print tab:** a **Walls and infill** group under Printing, with the **Infill** setting (Solid by default, saved in the project), **Compare walls and infill**, the list and a note. Comparing always runs at Fine, like Find best direction, and then Detail shows Fine too, so a picked option's results show at once. Analyses already made are reused.
     - **Kept analyses:** the app keeps the last 8 analyses by setup, so switching options, or going back to an earlier setup, shows its results without analyzing again.
     - **Find best direction** still assumes a solid print: only then does one analysis cover every direction. With walls and infill picked, its note says so. The order: pick the direction, then compare.
     - **The Optimize tab** ignores the infill: its shapes are for printing solid.
     - **Export:** the note says what to set in Bambu Studio, like "set 2 wall loops and 15% sparse infill with the gyroid pattern, keeping 5 top and 3 bottom shell layers". Since 6j the 3MF carries it, and only an STL's note says what to set.
     - **On the sample bracket,** upright at Fine (needs 4×): 2 walls + 15% weighs 11.2 g, prints in about 21 min and holds 3.3×; 4 walls + 15% 14.5 g, 22 min, 3.4×; 6 walls + 25% 18.7 g, 23 min, 7.1× (the lightest that holds); solid 24.5 g, 31 min, 11×. With 15% infill the knock breaks the infill inside the base, just above its 3 bottom layers. Comparing takes about 2 minutes: the solid analysis 30 s (Draft first), finding the walls 7 s, then about 30 s per option. Since 7, looking for solid spots adds about 2½ minutes more. Since 10, it's about twice as quick: the options after the first start from the one before.
     - `--compare` on the command line compares and screenshots the list.
     - **Code:** `infill.py` (the options, cutting the layers, the solid shares, weight and print time; `LAYER_HEIGHT` and the slicing moved there from `overlays.py`), and `analysis.compare_infill`.
     - Infill printed solid only where it's loaded: built as 7. Your own walls and infill: built as 8.
   - **6j. Bambu Studio extras in the 3MF — built, not opened in Bambu Studio yet.** The Print tab's 3MF carries the walls and infill picked, and both exports paint support blockers on the smooth faces. Bambu Studio's 3MF additions aren't documented, so the layout comes from its own projects (its calibration files) and its source code for 2.05.03, the version installed (`bbs_3mf.cpp`, `Plater.cpp`). Choices made while building it (2026-12-10):
     - **Settings on the part, not presets:** `Metadata/model_settings.config` gives the object Bambu Studio's own settings (`output.bambu_settings`): `layer_height` 0.2, `wall_loops`, `sparse_infill_density`, `sparse_infill_pattern` gyroid, `top_shell_layers` 5 and `bottom_shell_layers` 3. Solid is 100% infill with the rectilinear pattern (`zig-zag`), which Bambu Studio switches to itself at 100% (it says gyroid doesn't support it). There's no `project_settings.config`, so the user's printer, filament and process presets stay as they are. The part's settings show in Bambu Studio's object list and win over the process preset.
     - **Not passed off as Bambu Studio's:** the file still says it's made by printopt. Bambu Studio reads the part's settings and its support painting from any 3MF. Opened as a project (File → Open Project, or Open as project when it asks), it keeps both, though it says "The 3mf is not from Bambu Lab, load geometry data and color data only": it says that whenever a file has no presets of its own. Import geometry only (or File → Import) resets the part's settings but keeps the painting. Claiming to be Bambu Studio would only change that message.
     - **Support blockers:** every triangle of a smooth face gets Bambu Studio's support blocker paint (`paint_supports="8"`, a whole triangle in state 2). To find them, each triangle keeps its CAD face number through meshing and trimming (manifold3d's face ids, `FinishedShape.faces`), so the optimized shape's smooth faces are found too. A blocker stops supports under the face. It doesn't stop a support from an overhang above landing on it; the direction search doesn't check that either (see 6f).
     - **A smooth face that overhangs** in the print direction (only possible in a direction set by hand) gets a warning with the 3MF export: with supports blocked, it may sag.
     - **Left alone:** Bambu Studio's support settings (supports on or off, the overhang threshold, max bridge length), since supports are the slicer's job. **No layer-bonding preset** (decided 2026-12-10): published tests on generic PLA find a hotter nozzle bonds layers a bit better (up to about 10% stronger from 200 to 220 °C), but PLA Basic already prints at 220 °C, nothing tested it hotter on a P1S, the check couldn't count the gain, and printing hotter hurts overhangs and stringing.
     - **The export notes** say what the file carries and to open it as a project. An STL carries neither, so its notes still say what to set, and to paint the smooth faces by hand.
     - `--export` with `--screenshot` now waits a moment before the screenshot, so the export's notes show in it.
     - On the sample bracket (2 walls + 15%, smooth faces −X and −Y): 1,672 triangles, 166 painted (2,270 mm², exactly the two faces); the optimized shape paints its −Y face (36 triangles, 503.4 mm²).
     - Not checked yet: opening an export in Bambu Studio itself (the object list and the painted faces), and slicing it there to compare Bambu Studio's weight and print time with 6i's estimates.

7. **Solid where loaded (stress-based modifiers, the first job after v1) — built, not opened in Bambu Studio yet.** When the lightest walls and infill doesn't hold but a heavier option does, **Compare walls and infill** also looks for spots where printing the infill solid makes the light option hold, and lists that as one more row, like "2 walls, 15% infill, solid where loaded". The 3MF gets the spots as Bambu Studio modifiers set to 100% infill. Choices made while building it (2026-12-10):
   - **Finding the spots** (`analysis.solid_spots`): start from the light option's Fine analysis. The voxels touching a corner that uses over 100% of its allowed strength, in any load case, get a smooth blob reaching 2.5 mm past them (`SPOT_MARGIN`), and the part is analyzed again with them. That's repeated with the voxels still too weak, up to 4 rounds (`SPOT_ROUNDS`); when the voxels too weak are all in the spots already, the spots grow by 2.5 mm instead. It gives up, with a note under the list, once the spots make it as heavy as the next option that holds, or once all of it prints solid.
   - **The blobs** (`output.spot_blobs`): the distance from the marked voxels' middles, contoured at 2.5 mm with flying edges, so they're round, and blobs closer than 5 mm merge. Simplified by 0.05 mm, then trimmed with the part, so where they meet its faces they're on them exactly.
   - **Solid infill only, not more walls:** a modifier set to 100% infill only changes the infill, so the walls and solid layers stay as they are. Bambu Studio (from PrusaSlicer) merges regions with the same wall settings before making walls, so a spot gets no walls of its own. The check knows exactly what solid infill does: inside a spot every infill square of a layer counts as solid (`infill.plan_prints(spots=...)`), for the strength, the weight and the print time (at solid infill's speed). Extra walls inside a modifier would be harder to predict.
   - **Why it works:** the infill breaks at the same stretch as solid plastic (see 6i), so solid infill helps by being stiffer (17× at 15%): the load goes through the spot instead of stretching the infill there.
   - **The Print tab:** the row sits under its option, with its weight, time and strength. Picked, the Infill setting shows it as an item of its own, and the spots show in amber through the part: they're drawn on a renderer of their own on a top layer, with the same camera, half see-through and only their sides facing the camera. Picking an infill in the setting on its own drops the spots. The details under the results say "solid where loaded".
   - **Saved in the project** (the mesh, packed and compressed), only with walls and infill. The spots are made for one print direction and setup, but like the infill picked they stay when those change: Analyze checks them as they are, and comparing again looks for new ones. The direction search and the optimizer ignore them, like the infill.
   - **The 3MF:** each blob is a modifier part of the object (`subtype="modifier_part"`, with `sparse_infill_density` 100% and `sparse_infill_pattern` zig-zag), named "Solid spot 1", "Solid spot 2" and so on. With spots, the part and each spot are mesh objects of their own and the printed object is made of them as components, which is how Bambu Studio's loader builds an object's parts; the spots are `type="other"`, as Bambu Studio writes them, so programs that don't know Bambu Studio's extras leave them out. Checked against Bambu Studio 2.05's loader (`bbs_3mf.cpp`): components in the main model without a path, each part's `subtype`, and its other metadata read as its settings. The spots are turned and moved on the plate with the part. Import geometry only drops their 100% setting. An STL can't carry them: its note says to export a 3MF.
   - **On the sample bracket** (upright at Fine, needs 4×): 2 walls + 15% weighs 11.2 g and holds 3.3×. Solid where loaded weighs 12.3 g, prints in about 22 min and holds 5.0×, against 18.7 g for 6 walls + 25%, the lightest plain option that holds. It's one spot of 1.46 cm³ (7% of the part) along the inside corner, in the base under the fillet, from the bottom up to 8.7 mm, found in 2 rounds. Comparing now takes about 5 minutes (289 s), about half of it looking for the spots: each round is a Fine analysis of both load cases, about a minute. Since 10, each round starts from the one before, about 3 times quicker. The 3MF has the part (1,672 triangles) and the spot (3,236), all of it inside the part. Saved and opened again, the project keeps the spot.
   - Not built yet: checking an export in Bambu Studio itself (the modifiers in the object list, and the sliced weight and time). Since 11, spots step through 30%, 50% and solid, they're looked for with every option lighter than the lightest that holds, and your own infill areas (with their own walls) are built.

8. **Undo, and your own walls and infill — built and tested, not tried in the running app yet.** Both came with the first commit to GitHub (2026-12-11). Choices made while building them:
   - **Undo and redo** (`history.py`, Edit menu, Ctrl+Z, and Ctrl+Y or Ctrl+Shift+Z): everything the project saves about the setup (supports, loads, load cases, surfaces, the safety factor, the up direction, the print direction, detail, the overhang limit, the walls and infill with any solid spots, the optimizer's goal), not the selection or results. Going back to a setup that was analyzed shows its results again anyway, since the app keeps the last 8 analyses.
     - **Steps:** up to 100. The same setting changed again within 2 s is one step, so typing 250 into a box, or clicking its arrows a few times, undoes in one go; changed and changed back within that is no step at all. Adding or removing something (a load, a case) is always a step of its own.
     - **The Edit menu says what it would undo,** from comparing the setups before and after: "Undo print direction", "Undo loads", or "Undo changes" for several things at once. The status bar says what was undone, and the Setup tab shows the load case it changed.
     - **In a number box,** Ctrl+Z undoes the setup, not the box's own typing: the box changes the setup as you type, so the setup's undo covers it.
     - Opening a part or a project starts the history over.
   - **Your own walls and infill:** the Infill setting's last item, **Custom…**, makes one. It starts out like the option picked (2 walls + 15% if that's solid), with boxes for the walls (1–10) and the infill (10–95%), and is listed like "3 walls, 20% infill (custom)". Gyroid with 5 top and 3 bottom solid layers, like the others: other patterns are stronger one way than another, and the check can't tell.
     - **One at a time,** kept while another is picked, so the Infill setting still lists it, and saved in the project (`custom_infill`, a key like "custom:3:20"; numbers out of range are dropped on opening).
     - **Compare walls and infill** adds it as one more row, in order of weight, unless it prints like one of the four (2 walls + 15% is the default, say); only it gets analyzed if the others are current. Made after comparing, the note under the list says to compare again to add it. If it's the lightest and doesn't hold, the solid spots are looked for with it, as with any lightest option.
     - **Under 15% infill** (the lightest the published tests went, `infill.TESTED_FROM`), an orange note under the boxes says its strength is a guess, and so does the note under the list.
     - **The 3MF** carries it like the others (wall loops and infill density on the part), and an STL's note says what to set.
   - Not tried yet: both in the running app on Windows (`setup.cmd`, then `run.cmd`): the Edit menu and its shortcuts, and the Custom… item, its boxes and comparing with it.

9. **Moving around like Fusion, and the ViewCube — built and checked on Linux, not tried on Windows yet** (2026-12-11). Moving around the 3D view felt odd: VTK's trackball tumbled freely (the part rolled and up drifted), always turned around the middle of the part, and zoomed toward the middle of the screen; and the buttons weren't Fusion's (left-drag turned the view, right-drag zoomed, Ctrl+drag rolled). Now it's Fusion's buttons exactly (decided 2026-12-11) and a ViewCube in the top-right corner. Choices made while building it:
   - **The mouse** (`viewer.py`, with the camera math in `navigation.py`): middle-drag pans, Shift+middle-drag orbits, the scroll wheel and Ctrl+Shift+middle-drag zoom, a middle double-click fits. Pressing or letting go of Shift or Ctrl mid-drag switches from there. The left button only selects (a left drag does nothing); the right button does nothing, except the ViewCube's menu. VTK's own camera handling is off (`vtkInteractorStyleUser`).
     - **Orbit** is upright, like Fusion's constrained orbit: left and right turn around the model's up axis, up and down tilt and stop at straight down and straight up, and the horizon stays level. It turns around the point on the part where the drag started (the part's middle over empty space), shown as a green dot while orbiting. Dragging turns the part as a hand would: right turns it right, up tips its front up. 0.35° per pixel.
     - **Pan** keeps the point grabbed under the mouse. **Zoom** moves toward the point under the cursor (over empty space, toward the cursor at the depth of the view's middle), 0.8× a notch, and stops zooming out at 20 times the part's size.
     - Nothing lights up while the view moves.
   - **The ViewCube** (`viewcube.py`): a cube labeled TOP, BOTTOM, FRONT, BACK, LEFT and RIGHT, turning with the view, drawn by a renderer of its own in a 132-pixel square at the top right, on a layer over everything (the solid spots' layer is under it). Its TOP is the model's top, for "Z is up" or "Y is up".
     - **26 spots:** each face is cut into a 3 × 3 grid: the middle is the face, the strips along its edges the edges, the corners the corners. The spot under the mouse lights up blue, and clicking it turns the view to look from there, fitted to the part, in 0.28 s. Straight down at the top, the back is at the top of the screen; from below, the front.
     - **Around it:** the house (top left) goes home, the isometric view. Looking straight at a face, four triangles step to the next face over and two curved arrows turn the view a quarter on the screen. Dragging the cube orbits around the part's middle.
     - **Right-click:** Home, Fit all, and Perspective or Orthographic. Perspective is the default, as in Fusion; switching keeps the part about the same size.
     - The View menu (F, 1–4) turns smoothly too, as does Fit.
   - **Checked on Linux** with a virtual screen and real Qt mouse events (a script, not in the tests): all of the above, including that the grabbed point stays under the mouse when panning, orbiting and zooming (within 0.2 pixels). The camera math and the cube's shapes are in `tests/test_navigation.py`.
   - Not built: Fusion's other ViewCube menu items (setting the current view as home or as the front), its compass, and gesture navigation on a touchpad. Not tried yet: how it feels with a real mouse on Windows, and the speeds (orbit, zoom step).

10. **Faster Compare walls and infill — built and tested, not timed on the PC yet** (2026-12-11). Comparing on the sample bracket took 397 s in a cloud session (4 cores) and now takes 180 s, with the same results: each option holds the same within 0.3%, and the solid spots come out the same. The time went into two things: each analysis built its solver from scratch (3–4 s), and the knock case, where the bracket rests on its mount, took 12 rounds of solving to find where the base presses on it (about 50 s per option). Choices made while building it:
   - **One solver for all of it** (`analysis.Reuse`): the options and the solid-spot rounds are the same voxels and supports with other stiffness, so the solver built for the first only gets new numbers for the next (`ElasticSolver.update_scale`, which now takes new held corners too): about 1 s instead of 3–4. The options use the solid analysis' voxels instead of making them again.
   - **Each analysis starts from the one before:** where it pressed on the faces it rests against, and how it moved, scaled to the new stiffness (`ElasticSolver.best_multiple`). Solid first, then the options lightest first, then each round of solid spots from the round before. It still has to settle the same way (CONTACT_PULL), so the numbers come out the same; if the start doesn't hold the part still, it starts over from held all over, as before.
   - **On the bracket:** 2 walls + 15% still takes 10 rounds from where the solid part pressed (it presses on less of the base), but quicker ones: 46 s instead of 65 s. 4 walls + 15% and 6 walls + 25% settle in 1 round each, 16 s and 13 s instead of about a minute. A round of solid spots takes about 22 s instead of 70 s. And 2 walls + 15% now settles, where before it ran out of rounds just short of it.
   - Not changed: Analyze and Find best direction, which make one analysis (Fine runs Draft first and still solves from scratch). With walls and infill the solver takes about twice the steps it does on solid (the walls are 15 times stiffer than the infill next to them); a better smoother in the multigrid might cut that, not tried.

11. **Denser where loaded, and your own infill areas — built and tested, not opened in Bambu Studio yet** (2026-12-11). Three things 7 didn't do: spots only printed solid, only the lightest option got them, and there was no way to give part of the part its own walls and infill. Choices made while building it (decided 2026-12-11):
   - **A few steps of infill in the spots** (`infill.SPOT_LEVELS`: 30%, 50%, solid). A new spot starts at 30% (the lowest step above the option's infill); a spot that's still too weak goes up a step, and once it's solid it grows by 2.5 mm, as before. A spot is the voxels touching each other (at a face, edge or corner). Up to 6 rounds now (`SPOT_ROUNDS`), since stepping up takes more of them. In the 3MF each blob is a modifier with its own density, lightest first so the densest wins where they overlap, named "Solid spot 2 (50% infill)" (a solid one keeps the old name). Gyroid like the part, zig-zag at 100%. In the check, a spot's infill counts as that dense: d^1.5 as stiff, its plastic in the weight, and its lines in the print time. The row says "denser where loaded" unless all its spots are solid. Saved in the project with each triangle's density (old projects' spots are all solid).
   - **Where spots start is a setting** (added the same day): **Spots start at** on the Print tab, above Compare walls and infill (`Setup.spot_percent`, 10–100%, 30% to start, saved in the project). It's the first step; the others stay 50% and solid (`infill.spot_levels`), and steps no denser than the option's infill are skipped. At 100% every spot is solid, as in 7. The searches go by it, so comparing again after changing it looks again (the list says to), while the options' analyses are reused. On the bracket at Fine with few voxels (a test), starting at 100% makes solid spots, heavier than the 50% that's enough there.
   - **Spots for every option that doesn't hold and is lighter than the lightest that does,** not only the lightest. Each is its own search, with its own note when it finds nothing (they're listed together under the list), and comparing again reuses each one's if it'd be looked for the same way (`InfillComparison.spots_for`, by option).
   - **Walls stay as they are in the spots.** Only your own areas get walls (below), since a modifier with other walls becomes a walled island in Bambu Studio, which is a bigger change than the spots need.
   - **Your own infill areas** (`project.Zone` "infill", on the Setup tab under Surfaces): select faces, then set how deep it reaches into the part (1–50 mm, 5 to start), its walls (1–10, 4 to start) and its infill (10–100%, 40 to start). Its shape is the part within that depth of the faces (`output.area_shape`: a distance field from points on the faces, contoured with flying edges and trimmed with the part, kept with the part so it's made once; about 0.2 s for the bracket's hole at 3 mm). It only counts with walls and infill (`Setup.infill_areas`); printed solid, the editor says it changes nothing yet.
     - **Walled all round when its walls differ:** Bambu Studio (`Layer.cpp`, `make_perimeters`) makes walls once for all regions with the same wall settings, so an area with other walls than the part gets its own walls along its edge inside the part, and the rest of the part gets its walls along the cut too. `infill.plan_prints` does the same: walls are found for each group of the same wall count on its own. An area with the same walls only changes the infill.
     - **Areas win over spots:** they're listed after the spots in the 3MF, and the spots leave their voxels alone (a part too weak only inside an area gets a note to give the area more walls or infill).
     - Shown in pink: its faces in the setup, and the area itself through the part on the Print tab, like the spots. The analysis' details say "with your own infill area". Every option but Solid in Compare walls and infill uses them. In the 3MF each is a modifier "Infill area 1 (4 walls, 40% infill)" with `wall_loops`, the density and the pattern.
   - **On the sample bracket** (upright, Fine, needs 4×): 2 walls + 15% now holds with one spot of 1.25 cm³ at 30% infill along the inside corner: 11.3 g, holding 4.7× (solid spots took 12.3 g for 5.0×). 4 walls + 15% gets spots too: one of 1.17 cm³ at 30%, 14.6 g, holding 5.6×. Both are lighter than 6 walls + 25% (18.7 g), the lightest plain option that holds. Comparing takes 219 s in a cloud session (180 s before: one more search for spots), each search 2 rounds of about 20 s. With an infill area 4 mm deep around the loaded hole (at Fine with few voxels, in a script): one with the part's own 2 walls and 15% changes nothing, and one with 6 walls and 60% adds 0.5 g; the spots still go to the base, where it's weakest.
   - Not tried yet: opening such a 3MF in Bambu Studio (each modifier's settings in the object list, whether the walls around an area come out as the check assumes, and the sliced weight), and the Setup tab's new editor in the running app on Windows.

**After v1**, roughly in this order:
- ~~**Stress-based modifiers**~~: built as 7 (solid where loaded) and 11 (denser where loaded, your own infill areas).
- **The optimizer out of experimental — on hold** (decided 2026-12-10): it stays an experimental tab for now. The jobs planned for it, for when it comes back:
  - Smoothing can cut a thin link and drop a piece of the shape, seen on the quick test's coarse voxels since 6c (it notes it, but the shape keeps less than asked).
  - Always check the finished shape at Fine, and repair against that check, since Draft reads peaks low (the bracket's knock case: 6.1× at Draft, 4.6× at Fine).
  - Printability: teardrop holes, no new overhangs above smooth faces, thin spots marked in the 3D view.
  - Keep-out and room to grow: bodies named "keepout" or "grow" in the Fusion STEP first, then the sketch-and-extrude tool.
  - Fully optimizing the top 3 print directions to compare them.
  - Speed: time a Fine run, and start on the GPU only if it's too slow.
  - The gmsh check.

## Version 1 scope
Layers-only (changed 2026-12-09), plus comparing infill options (added the same day, after 6b): import a STEP file, pick faces for mounts and loads, one material (PLA Basic), several load cases, check how strong the part is with layer lines in mind, find the best print direction, compare a few wall and infill options for strength, weight and print time, and export a 3MF for Bambu Studio with the option picked. No reshaping in v1: the topology optimizer is built and stays visible as an experimental tab, but it isn't part of v1 and no more work goes into it until after v1.

## Material: Bambu PLA Basic
Source: Bambu Lab, *PLA Basic Technical Data Sheet V2.0* (https://cdn.shopify.com/s/files/1/0380/5149/files/Bambu_PLA_Basic_Technical_Data_Sheet.pdf). Values copied from the sheet.

| Property | Along layers (X-Y) | Across layers (Z) | Z vs X-Y |
|---|---|---|---|
| Young's modulus (ISO 527) | 2680 ± 130 MPa | 2160 ± 90 MPa | −19% |
| Tensile strength (ISO 527) | 39 ± 2 MPa | 35 ± 3 MPa | −10% |
| Elongation at break (ISO 527) | 12.2 ± 0.4% | 7.5 ± 0.3% | −39% |
| Bending modulus (ISO 178) | 2750 ± 60 MPa | 2370 ± 50 MPa | −14% |
| Bending strength (ISO 178) | 76 ± 3 MPa | 68 ± 2 MPa | −11% |
| Impact strength, unnotched (ISO 179) | 26.6 ± 2.8 kJ/m² | 13.8 ± 0.9 kJ/m² | −48% |
| Impact strength, notched (ISO 179) | 7.9 ± 1.2 kJ/m² | not listed | |

Other values from the sheet:
- Density 1.24 g/cm³.
- Heat deflection 54 °C at 1.8 MPa and 57 °C at 0.45 MPa; glass transition 60 °C. Parts soften in a hot car.
- Max overhang 55°, max bridge 30 mm.
- Recommended: nozzle 190–230 °C, bed 35–45 °C, fan 100%, speed under 300 mm/s, dry at 55 °C for 8 h.

How the test bars were made: nozzle 220 °C, bed 35 °C, 200 mm/s, 100% infill, and all specimens were annealed and dried at 55 °C for 8 h before testing. Real parts printed straight off the P1S will likely do worse, especially across layers.

What it means for the tool:
- Strength across layers is only ~10% lower on paper, but impact strength is about half and stretch before breaking is ~40% lower. The real risk is brittle snapping across layers: avoid peeling or pulling forces on layer lines and sharp corners.
- Use these numbers as a ceiling, with a conservative across-layer value. The independent P1S test below gives numbers for parts as printed (job 6c).

### As printed on a P1S (independent test)
Source: Chavez, Nevarez, Baez Avila, Drach (New Mexico State University), *Mechanical Performance and Internal Porosity of 3D Printed PLA Across Varying Parameters*, Solid Freeform Fabrication Symposium 2025 (https://utw10945.utweb.utexas.edu/sites/default/files/2025/48%20Mechanical%20Performance%20and%20Internal%20Porosity%20of.pdf). Bambu PLA Basic (Jade White) on a P1S with a 0.4 mm nozzle and Bambu Studio's defaults (220 °C nozzle, 55 °C bed, flow 0.98), 100% infill at ±45°, one wall, ASTM D638 type 1 bars 6 mm thick, five per setting. Not annealed: only the filament was dried (52 °C, 8 h).

At the default 0.20 mm layers and 0.42 mm lines:

| | Flat (along layers) | Upright (across layers) |
|---|---|---|
| Young's modulus | 2336 ± 30 MPa | 2354 ± 134 MPa |
| Strength | 34.1 ± 0.1 MPa (yield) | 29.8 ± 1.1 MPa (broke between layers) |
| Elongation at break | 8.8% | 3.3% |

Across all nine mixes of layer height (0.08, 0.20, 0.28 mm) and line width (0.31, 0.42, 0.62 mm): flat 29.0–34.9 MPa, upright 21.4–31.9 MPa. Thin 0.08 mm layers made the weakest upright bars (21.4–26.5 MPa); wider lines made upright bars stronger and flat bars a little weaker. Stiffness was about the same both ways (2120–2410 MPa).

What it means for the tool: as printed, along-layer strength is about 13% under the sheet's 39 MPa, and across-layer is 88% of along (the sheet says 90%), much closer than the 63% the tool assumed (24.5 of 39 MPa). Across-layer breaks are brittle (about 3% stretch). Stiffness doesn't change across the layers, so the tool doesn't need a different stiffness there.

Sliding (interlayer shear): no open independent number found. A 2020 study (Int. J. Adv. Manuf. Technol., https://doi.org/10.1007/s00170-020-06138-4, paywalled; only its summary as quoted by a search engine was seen, not checked) reports about 18 MPa for upright PLA bars in shear and 36 MPa for flat ones. Pull-apart ÷ √3 = 30 ÷ √3 ≈ 17 MPa is close to it.

Used since 6c: along the layers 34 MPa, pulled apart 30 MPa, sliding 30 ÷ √3 ≈ 17.3 MPa, stiffness 2340 MPa in every direction.

### Infill (gyroid)
Source: Sherrill and Bishay, *Effects of Infill Architecture, Density, and Wall Thickness on the Effective Mechanical Properties of 3D-Printed PLA*, Polymers 2026, 18(23), 3004 (https://doi.org/10.3390/polym18233004). Bambu PLA Basic on a P1S, sliced in OrcaSlicer 2.0.0 with 0.2 mm layers, ASTM D638 type 1 bars pulled along the layers, five per batch.

| Gyroid bar | Stiffness | Strength |
|---|---|---|
| 15%, no walls or solid layers | 143 MPa | 2.48 MPa |
| 15%, 5 solid layers top and bottom | 1584 MPa | 28.1 MPa |
| 60%, no walls or solid layers | 1565 MPa | |
| 60%, 5 solid layers top and bottom | 2462 MPa | |
| 60%, solid layers and 3 walls | | 33.0 MPa |

What it means for the tool: 15% gyroid alone is 6% as stiff and 7% as strong as solid PLA Basic as printed (2340 and 34 MPa, above). Used since 6i: gyroid at density d is d^1.5 as stiff and as strong as solid (5.8% at 15%), a little on the safe side of both. At 60% it's on the safe side by more (46% vs the 67% measured). The bars with solid layers show the skin carrying most of the load, as the tool has it; their thickness isn't stated, so they can't be checked exactly. Infill pulled across its layers wasn't tested: assumed to scale the same way.

## Load cases
A load case is a set of forces that act at the same time. A part can have several (for example its normal weight plus a sideways bump), and it must survive all of them.

Load types for v1 (decided):
- **Force on a face:** pick one or more faces, enter kg or N, and choose a direction: down, straight into or out of the face, or along an axis. The force spreads evenly over the face.
- **Bolt load:** pick a hole, enter the force and direction. It pushes only on the side of the hole the bolt is pulled toward (a "bearing" load), not all around it.
- **Torque:** pick a face or hole and enter the twist in N·m, or as kg at a distance (1 kg on a 10 cm lever ≈ 1 N·m). It twists around the hole's axis or the face's normal.

Also decided for v1:
- Supports: fixed face, bolt hole, and since 6d a face it rests against (push but not pull), with bolts that clamp the part to it instead of holding rigidly.
- Several load cases per part, designed for the worst one. Every case gets checked in every print orientation.
- Safety factor around 2 by default, with "constant load" (PLA creeps) and "shock" options that add margin.

## Keep-in and keep-out zones (decided)
- **Keep-in** is material the optimizer can't remove. **Keep-out** is space that must stay empty.
- **Automatic keep-in:** every face with a load or support keeps a layer about 2 mm thick (5 wall lines on a 0.4 mm nozzle). Bolt holes keep a ring about as wide as the bolt (M4 hole → 4 mm ring).
- **Manual keep-in:** click a face and set a thickness.
- **Tool access:** an automatic keep-out cylinder above each bolt hole, so the bolt and a hex key still fit. Can be turned off per hole.
- **Sketch and extrude tool, built in:**
  1. Pick a plane: a flat face of the part, or a standard plane (top, front, side), with an optional offset.
  2. Sketch rectangles, circles and lines with dimensions typed in mm, snapping to the part's edges, corners and hole centers.
  3. Extrude a set distance, both directions, or through the whole part.
  4. The result is a new body (shown see-through red) that stays editable.
  - No sketch constraints in v1 (Fusion-style "keep horizontal", "equal length" rules). Typed dimensions plus snapping instead.
  - The same tool makes keep-out bodies, keep-in bodies, and extra blocks that give the optimizer room to grow.
- **Design space:** the imported part is the maximum shape and the optimizer only carves material away, unless extra blocks are added with the sketch tool.
- **Backup:** keep-out bodies modeled in Fusion and exported in the same STEP (bodies named "keepout").

## Printability (decided)
- **Supports are the slicer's job.** The tool never makes supports; Bambu Studio does. Overhangs are allowed in general.
- **Smooth faces:** the user clicks faces that must come out smooth, like a visible front or a face that slides against another part.
  - They become keep-in, so they can't be carved away.
  - A smooth face can't be an overhang in the chosen print orientation. Orientations that break this are ruled out.
  - No new overhang directly above a smooth face, because its supports would stand on it.
  - Overhang limit for these checks: 45° from vertical by default, adjustable up to 55° (the PLA Basic sheet's max).
  - Export: support blockers painted on the smooth faces in the 3MF (6j).
- **Minimum strut thickness:** about 1.6 mm (4 wall lines with a 0.4 mm nozzle).
- **Minimum gap:** about 1 mm, so nearby struts don't fuse.
- **Flat base:** the face on the bed becomes keep-in, and the orientation search prefers a large flat contact area.
- **Sideways holes:** warn, and offer a teardrop shape (pointed top that prints without support).
- **Bridges:** treated as overhangs in the smooth-face checks. Since 6f, the support estimate doesn't count bridges up to 30 mm (PLA Basic's longest) or the tops of holes lying sideways.
- **Build volume:** check the part fits the P1S's 256 × 256 × 256 mm in the chosen orientation.

## Orientation search (decided)
- **Candidates:** every flat face lying on the bed (like Bambu Studio's "lay on face"), plus about 200 evenly spread directions. Only the up direction matters; spinning the part on the bed doesn't change the layers.
- **Ruled out:** a smooth face would be an overhang, or the part doesn't fit in 256 mm.
- **Score, strength first:** for each load case, how close the part gets to breaking. The check covers stress pulling layers apart and stress sliding layers past each other, using the across-layer numbers. Bambu's sheet has no sliding (interlayer shear) strength, so estimate it until calibration.
- **Tiebreakers:** less support, less height (faster print), bigger flat base. Balanced on an edge or a corner only if at least 25% stronger than standing on a face (6f).
- **Keeping it fast:**
  1. Compute the stresses in the original part once and check every direction against them. Close enough for ranking, and nearly instant.
  2. Run the full optimization on the top 3.
  3. Show them side by side with a color map of where layers get pulled apart. The user picks.
  - First version (6a, built): the ranked list from step 1 only, and the user picks from it. Steps 2 and 3 come later, as a button.
- **Manual override:** skip the search and lock an orientation.

## Output (decided)
**Shape**
- The raw optimizer result (voxels) is wrapped in a smooth surface with marching cubes, then smoothed further.
- Keep-in areas stay exact: bolt holes, smooth faces and the flat base keep their original CAD shape. How: where the shape is solid at the part's outside, the smooth surface is let out a little past it, then trimmed with the original part (a mesh boolean, like Combine → Intersect in Fusion), using manifold3d. Everything the optimizer didn't carve comes back as the real CAD faces; only the carved surfaces are new. This works because the optimizer only ever removes material.
- Checked to be watertight (closed, no gaps), and re-checked against the 1.6 mm strut and 1 mm gap rules after smoothing (a warning, not a fix).
- The exported shape is turned back into voxels and analyzed once more, so the safety factors shown are for the exact file that gets printed.
- Exported from the Optimize tab as 3MF, already turned to the chosen orientation, flat on the bed and centered on the P1S plate. STL optional. Fusion can open the 3MF as a mesh.
- The 3MF is written directly (it's a zip file with the mesh in XML), not with lib3mf: Bambu Studio's extras for step 6 are its own files in that zip, which lib3mf doesn't know about anyway.

**Print settings in the 3MF**
- The walls and infill picked on the Print tab (6i), written into the file as Bambu Studio's settings for the part, so the print matches what was analyzed (6j). An STL can't carry them, so its export note says what to set in Bambu Studio.
- Support blockers painted on the smooth faces (6j).
- No strength preset (decided 2026-12-10, see 6j): no published test shows it clearly helps PLA Basic on a P1S.
- Solid spots (7): modifier parts set to 100% infill where it's loaded most, so a light print holds without printing all of it heavier.

**Report** (on the Optimize tab; no separate report file in v1)
- Weight, compared to the original part.
- Safety factor for each load case ("holds 2.4× this load").
- The weakest spot, and whether it fails by layers pulling apart.
- The stress color map.

**Project file:** saves the part, loads, zones and settings, and the optimized result, so a design can be reopened and tweaked without running the optimizer again.

## Speed (decided)
The slow part is the analysis: a big equation solve every optimizer step, for every load case, often 100+ steps.
- **Voxel grid for optimizing:** every block is the same cube, so one cube's math is reused everywhere. Matrix-free solver: it never builds the giant equation table.
- **Multigrid solver:** a low-res solve speeds up the full-res one.
- **Coarse to fine:** rough shape on a coarse grid first, then refine.
- **Warm start:** each solve starts from the previous step's answer.
- **Draft vs final:** the top 3 orientations run at draft quality; only the chosen one runs at final quality. Final needs voxels around 0.5 mm to get 1.6 mm struts right.
- **Live preview:** the shape updates as it forms, and the run can be stopped anytime.
- **Final check:** gmsh meshes the finished shape for an accurate stress check and the report (stress around bolt holes and so on).
- **Hardware:** CPU first so it runs on any PC; GPU later for fine detail. This PC has an NVIDIA RTX 2070 Super (8 GB), so CuPy or PyTorch with CUDA will work.
- **Target, not a promise:** a draft in a couple of minutes, a final result in about 10–20 minutes on a normal PC.

## Tech stack (decided)
A Python desktop app:
- **Window and buttons:** PySide6 (Qt).
- **3D view:** PyVista, with face picking and color maps, inside the Qt window.
- **CAD:** build123d (on OpenCascade): STEP import, faces, sketch and extrude.
- **Meshing:** gmsh. **Smooth surface:** VTK's flying edges (a fast marching cubes, through PyVista), then Taubin smoothing.
- **Solver:** NumPy/SciPy, sped up with Numba. GPU later with CuPy or PyTorch.
- **3MF:** written directly (a zip file with XML), not lib3mf, since Bambu Studio's extras go in the same zip as their own files. **Mesh booleans:** manifold3d, for trimming the smooth shape with the original part.
- **Environment:** uv, pinned to a Python version all the libraries support (3.14 may be too new for some). The environment lives outside OneDrive.
- **License:** gmsh is GPL, so a shared version with gmsh included has to be open source.
- Not for v1: running fully in the browser, or writing it in C++.

## Calibration idea
**Dropped (2026-12-09):** no break tests at home; the numbers come from published tests (job 6c). The idea was:

Print small test bars flat and standing up, break them with a luggage scale or hanging weights, and enter the breaking loads. That gives numbers for your filament, profile and printer.

Also needed: a test for layers sliding past each other (interlayer shear), since Bambu's sheet doesn't give that number. Bars printed at 45° put equal pull and slide on the layers, which gives it.

## Topics still open
1. ~~Material data~~ — PLA Basic chosen (above). No home calibration: the numbers come from published tests (job 6c).
2. ~~Load cases~~: decided (see Load cases above).
3. ~~Keep-out and keep-in zones~~: decided (see Keep-in and keep-out zones above).
4. ~~Printability~~: decided (see Printability above).
5. ~~Orientation search~~: decided (see Orientation search above).
6. ~~Output~~: decided (see Output above).
7. ~~Speed~~: decided (see Speed above).
8. ~~Validation~~: no break tests at home (decided 2026-12-09). The numbers come from published tests (6c), and the safety factor covers what they can't.
9. ~~Tech stack~~: decided (see Tech stack above).
