# printopt

Make 3D printed parts stronger: topology optimization that knows about layer lines.
Import a part from Fusion, mark where it's mounted and where forces act, and get the strongest printable version for your printer.

Work in progress. See [NOTES.md](NOTES.md) for the design and what's built so far.

## Setup (once)

```powershell
.\setup.cmd
```

This creates the Python environment in `%LOCALAPPDATA%\printopt\venv`, outside OneDrive. It needs Python 3.12 and uv, and downloads about 1.8 GB of libraries. Running it again is safe and only installs what's missing.

## Run

```powershell
.\run.cmd
```

Open a part with a file path, or try a built-in sample:

```powershell
.\run.cmd "C:\path\to\part.step"
```

```powershell
.\run.cmd --sample bracket
```

Or open the sample project, which has supports, loads and two load cases set up:

```powershell
.\run.cmd samples\bracket.printopt
```

## Tests

```powershell
.\test.cmd
```

## Using it

- **Open a part:** File → Open (Ctrl+O), or drop the file on the window. STEP keeps the real faces (in Fusion: File → Export → STEP), and so does IGES. STL, 3MF (Bambu Studio projects too), OBJ, PLY and AMF files open too, and zip files of them: then the holes, flats and rounded edges are worked out from the triangles, and simple faults in the mesh are fixed. When a file holds several parts, you pick one. Fusion's own .f3d files and other CAD programs' own formats can't be read: export STEP.
- **Select:** click a face. Ctrl+click adds more or removes one. Click empty space to clear. A hole is selected as a whole, even when it's made of several CAD faces.
- **Move around** (as in Fusion): middle-drag to pan, Shift+middle-drag to orbit around the point you grab (up stays up), scroll to zoom toward the cursor, Ctrl+Shift+middle-drag to zoom, double-click the middle button to fit.
- **ViewCube** (top right): click a face, edge or corner to look from there, drag it to orbit, the house goes home. Looking straight at a face, the triangles step to the next face and the curved arrows turn the view. The compass ring at its foot turns the view around the up axis when dragged, and N, E, S or W looks from that side (N is the back). Right-click it to set the current view as home or as the front (or reset them), or for perspective or orthographic. On the Print and Optimize tabs its TOP is the printer's: it looks straight down at the plate.
- **Views:** F fits the part, 1 isometric, 2 top, 3 front, 4 right.

### Setting up a part

1. Select faces, then click a button under **Add from selection**. Hover a grayed-out button to see why it can't be used.
   - **Supports:** Fixed (glued or clamped), Bolted hole, or Rests against: a face that sits against a wall, shelf or table. Mark the face the part is bolted against this way, and the bolts clamp it there, held under the bolt heads like a real mount. Without it, bolted holes are held rigidly at both ends, and a tip at the bottom of the panel says so.
   - **Loads:** Force (spread over the faces), Bolt load (one hole) or Torque (one hole, pin or flat face). Enter kg or N; torque in N·m or as kg on a lever.
   - **Surfaces:** Smooth (no supports may touch it), Keep-in (material the optimizer must keep) or Infill area: the part near these faces prints with its own walls and infill. Set how deep it reaches into the part (5 mm to start), its walls (1–10) and its infill (10–100%). It only counts when the part is printed with walls and infill (see the Print tab), and then the analysis, Compare walls and infill and the 3MF all use it.
2. Click an item in the **Setup** list to edit it or delete it (Delete key). Its faces get selected in the 3D view.
3. **Load cases** are sets of loads that act at the same time. Add one with **+**. Supports and surfaces apply to every case; loads belong to the case shown. Tick **Constant load** (×1.5) or **Shock** (×2) for extra margin on top of the safety factor.
4. If the model was made with Y up, set **Up direction** so "down" points the right way.
5. Fix anything listed in orange at the bottom of the panel (tips in gray are optional), then save with Ctrl+S.

In the 3D view, supports are green (fixed), teal (bolted) and blue (rests against), loads are red with arrows (for the load case shown), smooth faces are purple, keep-in faces are gold and infill areas' faces are pink. On the Print tab, with walls and infill, the infill areas show in pink through the part.

### Choosing how to print it

Open the **Print** tab. It picks the print direction, checks how strong the part is printed that way, and exports it for printing, without changing its shape.

1. **Print with:** which side of the part faces up on the printer. The layers stack in that direction, and prints are weakest across the layers. To print on a flat face, select it and click **Lay selected face on the bed**. A see-through plate shows the bed, and the part sits on it as it'll print, turned as in the exported 3MF: the plate stays level and the part tips onto it when the print direction changes. The Setup tab shows the part as modeled, since loads like "down" go by the model's own up. **Layer lines** (on unless you untick it) draws lines around the part where the layers meet, to see how they run. Real layers are 0.2 mm, too close to tell apart, so it draws every few: a round number apart, the same whichever way it's printed (every 1 mm on the sample bracket). The corner of the 3D view says how far apart they are.
2. **Find best direction** checks about 200 print directions and lists the best few. It always works at Fine detail: it analyzes at Fine first unless there are current Fine results (about 40 s on the sample bracket), and then switches **Detail** to Fine, so the results match the list. Each row shows what's on the bed, how strong it is, how much surface would need supports, and how tall it prints. Bridges don't count as needing supports: a gap up to 30 mm between two walls (the longest bridge on the PLA Basic sheet), or the top of a hole lying sideways, up to about 40 mm across. It then fine-tunes the strongest to within about a quarter of a degree, so the best angle can lie between the ones checked. The first row is the strongest way the part stands on a face. If it's stronger still at some other angle, balancing on an edge or a corner (which needs a brim and supports to stay up), that's the second row, **Strongest overall**, saying how much more it holds. Then come others about as strong that are easier to print. When it's done, the part turns to print the first way (Edit → Undo turns it back); click another row to print that way instead. But when the strongest overall holds at least 2% more, it's up to you: the 3D view shows both side by side, each on the plate as it would print and colored by how much of its strength it uses (turn one and the other turns along). Click **Print this way** under one, or **Keep as it is**. The results and colors update right away. Directions where a smooth face would hang over, or the part wouldn't fit the printer, are left out. Exporting a part that balances on an edge or a corner reminds you to turn on supports and a brim in Bambu Studio.
3. **Overhangs up to:** how far past vertical a surface can lean before it needs supports (45° by default, up to 55°). The search uses it.
4. **Detail:** how small the voxels (tiny cubes) are that the part is cut into for the analysis. Draft is quick, for trying changes while you set up. Fine has about five times as many: slower, and more accurate at small fillets and sharp corners, where parts usually break. Use it for the final check.
5. **Walls and infill:** how the part is filled. A slicer prints walls around each layer, solid layers under the top and over the bottom (5 and 3 in Bambu Studio), and a light infill inside. **Infill** is Solid until you pick something else. **Compare walls and infill** analyzes the part, printed the way set above, with four options: 2 walls and 15% infill (Bambu Studio's default), 4 walls and 15%, 6 walls and 25% (like Bambu's Strength preset) and solid, all with gyroid infill (a wavy pattern that's about as strong every way). Each row shows the walls and infill and how strong it is; the lightest one that holds is in bold. Click a row to print with it: the results, the colors and the export use it. Like Find best direction, it always works at Fine and then switches **Detail** to Fine. On the sample bracket the options take a minute or two: the first takes longest, and each after it starts from the one before (analyses already made are reused). Pick the print direction first: Find best direction assumes a solid print, and a comparison is for one direction.

   If some option holds, then for each lighter one that doesn't, it also tries **denser where loaded**: that option, with denser infill only in a few spots around where it's loaded most. It finds where the part is too weak, puts a smooth blob around those places at 30% infill, analyzes again, and raises a spot that's still too weak to 50%, then solid, then grows it, until it holds. Each spot gets the least infill that does it. **Spots start at** (above the Compare button) sets that first step: lower it (to 20%, say) so spots that need only a little get less, or raise it so none gets less than you want; at 100% every spot prints solid. It's saved in the project; compare again after changing it. Each that works is one more row, under its option, like "2 walls, 15% infill, denser where loaded" (or "solid where loaded" when all its spots are solid). On the sample bracket that one holds at 11.3 g, with one spot at 30%, where the lightest plain option that holds weighs 18.7 g. Comparing it takes about 4 minutes in a cloud session. Picked, the spots show in amber through the part, the less dense ones fainter. If the spots would weigh as much as the lightest option that holds, or can't make it hold, the note under the list says so. Looking for them takes a few more analyses, each starting from the one before. Picking an infill in the **Infill** setting on its own drops the spots. Your own infill areas (on the Setup tab) count in every option but Solid, and the spots leave them as they are.
6. Click **Analyze**. It runs in the background and can be stopped.
7. Click **Export for printing…** to save the part as it is, turned to the print direction (see Exporting for printing below).

The results list shows each load case: how many times its load the part holds before breaking, and how many times it needs to hold (the safety factor, times 1.5 for a constant load or 2 for shock). With two or more cases, **All load cases** colors each spot by the case that loads it most. Click a row to see it on the part, with the weakest spot marked and a double arrow there showing which way the stress pulls: straight across the layer lines it pulls them apart, slanting across them it makes them slide (the heads point in where it mostly pushes). Its label says how much of the allowed strength it uses there and how it would break: the plastic itself breaking, layers pulled apart or layers sliding. With walls and infill it can also be the infill breaking: that's inside the part, under the walls, where the colors on the surface can't show it.

At Fine, the analysis runs Draft first too, and each case says what Draft read. About the same means the voxels are small enough. If Fine reads more than 10% lower, it says so in orange: the weakest spot is probably a sharp or tight corner the voxels can't follow, so the real number could be lower still, and a bigger fillet there helps.

The color map shows **strength used**: light blue is barely loaded, dark blue is close to the limit, and 100% means just strong enough for the safety factor. Red is too weak. Gray areas are held by a support: the model holds them perfectly still, which makes stress right at their edges unreliable, so they're not checked. Hover over the part for the exact number.

Changing the print direction or safety factor updates the results right away. Changing supports, loads or detail needs a new Analyze; until then the results are marked out of date. So does a new print direction with walls and infill picked, since the walls follow the layers. Going back to a setup analyzed a moment ago shows its results again. The suggested directions also go out of date when the loads, safety factors, smooth faces or overhang limit change, and the compared walls and infill when the setup or the print direction changes.

### Optimizing the shape (experimental)

Open the **Optimize** tab. It uses the print direction and detail from the Print tab. It's experimental: optimized shapes haven't been tested on real prints yet, and version 1 is about the Print tab.

1. Pick a **goal**:
   - **Lightest that holds:** as little plastic as possible while every load case keeps its safety factor.
   - **Strongest for a weight:** keep the share of plastic you choose (with its weight in grams), as strong as it can be.
2. Click **Optimize**. The shape shows up in the 3D view as it forms, with the original part faintly behind it. Draft takes a few minutes on the sample bracket. **Stop** finishes early and keeps the shape so far.

It only takes plastic away. It keeps 2 mm under every loaded and held face, a ring as wide as the bolt around bolt holes, smooth and keep-in faces, and the face on the bed. Struts thinner than about 1.6 mm get thickened and gaps under 1 mm get filled.

When it's done, the shape is smoothed. Everything the optimizer didn't carve keeps the part's exact faces, so holes, flats and the bed face come out as modeled. Then the finished shape gets a full strength check: the list shows each load case like the Print tab, and the shape is colored by strength used. The summary gives its weight next to the original's (printed solid, as the check assumes). If smoothing left a wall thinner than 1.6 mm or a gap narrower than 1 mm, a note says where. Any change to the setup, print direction, detail or goal marks the shape out of date.

### Exporting for printing

**Export for printing…** on the Print tab saves the part as it is; the one under the result on the Optimize tab saves the optimized shape. Either way it's a 3MF (or STL) turned to the print direction, flat on the bed and in the middle of the P1S plate, ready to open in Bambu Studio. A long part that only fits corner to corner is turned on the plate. If it doesn't fit the printer's 256 mm at all, it's still saved, with a warning. The Print tab also warns if the part is too weak printed that way, or hasn't been analyzed with this setup, and notes when it was only checked at Draft, or when the Fine number hasn't settled.

The 3MF also carries what Bambu Studio needs to print it the way it was checked:

- **Walls and infill:** the ones picked on the Print tab, set on the part itself: wall loops, sparse infill density with the gyroid pattern, 5 top and 3 bottom shell layers, and 0.2 mm layers. Solid is 100% infill. Optimized shapes are always for printing solid. Bambu Studio shows these on the part in its object list, over your process preset; your printer, filament and process presets stay as they are.
- **Spots**, with "denser where loaded" or "solid where loaded": each spot is a modifier on the part (listed under it as "Solid spot 1", or "Solid spot 2 (50% infill)", and so on) set to its infill, so the infill inside it prints denser while the walls and the rest stay as picked.
- **Infill areas**, your own: each is a modifier on the part ("Infill area 1 (4 walls, 40% infill)") set to its walls and infill. With other walls than the rest of the part, Bambu Studio walls it all round, inside the part too, and walls the rest of the part along it: the analysis counts those walls. Where an area and a spot overlap, the area wins.
- **Support blockers** painted on the smooth faces, so Bambu Studio puts no supports under them. If a smooth face would hang over in the print direction, the export warns that it may sag.

Open the file in Bambu Studio as a project: File → Open Project, or drop it on the window and pick **Open as project** if it asks (it does when something is on the plate already). Bambu Studio then says it loads only the geometry, because the file has no presets of its own, but the part keeps its settings. **Import geometry only**, or File → Import, drops the walls and infill, the spots' and the infill areas' settings (the blockers stay). An STL carries none of these, so then the export says what to set in Bambu Studio, and to export a 3MF to keep the spots and areas.

### Project files

Ctrl+S saves the setup as a `.printopt` file next to the part. It stores the path to the part's file (and which part, if the file holds several), not a copy. If you change the part in Fusion and export it again, the project still opens: faces are found again by their shape and position, and you get a list of anything that changed or went missing.

The optimized shape is saved too. Opening the project rebuilds and checks it again in a few seconds. If the part's file changed since, the saved shape is left out. Spots picked on the Print tab are saved with the walls and infill, and infill areas with the other surfaces.

## Code layout

| File | What it does |
|---|---|
| `src/printopt/formats.py` | Opening part files: STEP, IGES, STL, 3MF, OBJ, PLY, AMF and zips, the parts in each, and what closed formats say |
| `src/printopt/geometry.py` | The part: CAD faces and features (holes, flats, fillets) from a STEP or IGES shape, meshes for display |
| `src/printopt/meshes.py` | Parts from meshes: fixing the triangles, splitting them into parts, working out holes, flats and rounded edges |
| `src/printopt/body_dialog.py` | Picking one part from a file that holds several |
| `src/printopt/project.py` | The setup (supports, loads, load cases, surfaces), its rules, and project files |
| `src/printopt/overlays.py` | Colors and arrows that show the setup in the 3D view, the layer lines, and the surface and colors of optimized shapes |
| `src/printopt/setup_panel.py` | The Setup tab: buttons, load cases, the list and the editors |
| `src/printopt/voxels.py` | Turns the part into voxels and measures how full the edge voxels are |
| `src/printopt/fem.py` | The stress solver: brick elements and a matrix-free multigrid solver |
| `src/printopt/strength.py` | How close a stress is to breaking, along and across the layers |
| `src/printopt/infill.py` | Walls and infill: the options, spots and infill areas, which part of each layer prints solid (and how dense the rest is) in a print direction, and the weight the options are sorted by |
| `src/printopt/analysis.py` | Runs the analysis for a setup, checks each load case for a print direction, compares walls and infill, and finds solid spots |
| `src/printopt/orientation.py` | The print direction search: directions to try, fine-tuning the strongest, support (bridges found on a voxel grid) and fit for each, the strongest on a face and overall, the ranking |
| `src/printopt/analysis_panel.py` | The Print tab: print direction, Find best direction, overhang limit, detail, walls and infill, Analyze, Export, results list |
| `src/printopt/choice.py` | Picking a print direction side by side: two 3D views that turn together, each with a button |
| `src/printopt/mma.py` | How the optimizer takes a step (the Method of Moving Asymptotes) |
| `src/printopt/optimize.py` | The optimizer: keep-in rules, filter, strength slopes, coarse to fine, final tidy-up and check, saving and restoring results |
| `src/printopt/output.py` | The finished shape: smoothing, trimming with the part, the thin-spot check; the part as it is; the spots' blobs and the infill areas' shapes; 3MF (with Bambu Studio's settings, spot and infill-area modifiers and support blockers) and STL files |
| `src/printopt/optimize_panel.py` | The Optimize tab (experimental): goal, Optimize and Stop, the result, Export |
| `src/printopt/viewer.py` | 3D view: hover highlight, click to select, colors and symbols, the stress color map, layer lines, optimized shapes |
| `src/printopt/app.py` | Main window, menus, opening, saving and exporting |
| `src/printopt/materials.py` | Material data for Bambu PLA Basic: the data sheet, and the numbers the check uses for parts as printed |
| `src/printopt/samples.py` | Sample parts, also written to `samples/` |
| `tests/` | Automated tests |

License: GPL-3.0-or-later (gmsh, which the tool uses, is GPL).
