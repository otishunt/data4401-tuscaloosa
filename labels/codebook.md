# Hand-labeling codebook (Phase 2)

Label every **training** photo (alex/ + kelly/) with 1 = yes, 0 = no. Leave a cell blank only if you truly can't tell.
Column names must match the `labels/feature_labels.csv` header (generate it with
`python src/phase2.py --make-template`). Edit this list as a team before labeling; the script reads whatever
columns are in the CSV, so you can add or remove features freely.

**Labeling tips**
- Split the photos between teammates, then have everyone double-label ~30 shared photos and check agreement.
  If agreement on a feature is poor, tighten its definition or drop it.
- Label **blind to the author** if you can (shuffle filenames / hide the folder) so your own priors
  about Alex vs Kelly don't leak into the labels.

## Content (≥ 5 required)
| column | question |
|---|---|
| `people` | Is at least one person clearly visible? |
| `child` | Is a child the subject or a prominent part of the photo? |
| `animal` | Is there an animal (pet, wildlife, livestock)? |
| `food_drink` | Is food or drink a subject? |
| `architecture` | Is a building, monument, or built structure a main subject? |
| `nature_landscape` | Mountains, forest, beach, desert, or similar natural scenery? |
| `water` | Is a body of water (ocean, lake, river, pool) visible? |
| `text_signage` | Is readable text or a sign visible? |
| `vehicle` | Is a car, train, plane, boat, or bike visible? |
| `sports_event` | Is it a sports game, concert, show, or other organized event? |

## Composition (≥ 5 required)
| column | question |
|---|---|
| `outdoors` | Is the photo taken outdoors? |
| `subject_centered` | Is the main subject roughly in the centre of the frame? |
| `background_in_focus` | Is the background sharp (deep depth of field)? |
| `close_up` | Is it a close-up, with the subject filling most of the frame? |
| `wide_shot` | Is it a wide/panoramic-style scene with no single subject? |
| `horizon_visible` | Is a horizon line visible? |
| `tilted` | Is the camera noticeably tilted (horizon or verticals not level)? |
| `low_light` | Is it night, indoors-dim, or generally dark? |
| `vivid_colors` | Are the colours highly saturated or vivid? |
| `posed` | Are people posing for the camera? (0 if there are no people or it's candid) |
| `selfie` | Is it a selfie or a photo of the photographer? |
| `sky_dominant` | Does the sky take up more than about a third of the frame? |
