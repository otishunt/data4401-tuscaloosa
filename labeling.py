import csv
import random
from pathlib import Path
import tkinter as tk
from PIL import Image, ImageTk

ROOT = Path(__file__).parent
FOLDERS = {"Alex": ROOT / "Alex", "Kelly": ROOT / "Kelly"}
seed = 67
max_size = (900, 650)

# This space will be used to describe the photos
# Fix this later..... need to make sure that these are good labels....
FEATURES = [
    # --- content ---
    ("people",      "content",     "Is there at least one person?"),
    ("animal",      "content",     "Is there an animal?"),
    ("food",        "content",     "Is food or drink a main subject?"),
    ("building",    "content",     "Is a building or architecture prominent?"),
    ("nature",      "content",     "Is it mainly a nature/landscape scene?"),
    ("water",       "content",     "Is there water (ocean, lake, river, pool)?"),
    ("text",        "content",     "Is there readable text or signage?"),
    ("indoors",     "content",     "Was it taken indoors?"),
    ("vehicle",     "content",     "Is there a vehicle?"),
    ("plants",      "content",     "Are flowers/plants a main subject?"),
    
    # --- composition --- 
    ("bg_focus",    "composition", "Is the background in focus?"),
    ("centered",    "composition", "Is the main subject centered?"),
    ("horizon",     "composition", "Is a horizon line visible?"),
    ("closeup",     "composition", "Is it a close-up (subject fills frame)?"),
    ("sky_big",     "composition", "Does sky take up >1/3 of the frame?"),
    ("low_light",   "composition", "Is it dark / night / low light?"),
    ("warm",        "composition", "Are warm colors (red/orange/yellow) dominant?"),
    ("tilted",      "composition", "Is the camera noticeably tilted?"),
    ("looking_up",  "composition", "Is the shot angled upward?"),
    ("symmetry",    "composition", "Is the composition strongly symmetric?"),
]


def load_image_list():
    """Every Alex/Kelly image, shuffled with a fixed seed."""
    items = []
    for author, folder in FOLDERS.items():
        for p in sorted(folder.glob("*.png")):
            items.append({"image_id": f"{author}/{p.name}", "path": p, "author": author})
    random.Random(seed).shuffle(items)
    return items


def load_done(out_csv):
    """image_ids already labeled, so we can resume."""
    if not out_csv.exists():
        return set()
    with open(out_csv, newline="") as f:
        return {row["image_id"] for row in csv.DictReader(f)}


def append_row(out_csv, row):
    """Write one image's labels immediately (crash-safe)."""
    fieldnames = ["image_id", "author", "labeler"] + [k for k, _, _ in FEATURES]
    is_new = not out_csv.exists()
    with open(out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


# the Graphic User Interface..... Labeler

class Labeler:
    def __init__(self, root, items, labeler, out_csv):
        self.root, self.items, self.labeler, self.out_csv = root, items, labeler, out_csv
        self.i = 0
        self.f = 0
        self.answers = {}

        self.img_label = tk.Label(root)
        self.img_label.pack()
        self.q_label = tk.Label(root, font=("Arial", 18))
        self.q_label.pack(pady=10)
        self.progress = tk.Label(root, font=("Arial", 11))
        self.progress.pack()
        tk.Label(root, text="y = yes   n = no   Backspace = undo   q = quit").pack(pady=5)

        root.bind("y", lambda e: self.answer(1))
        root.bind("n", lambda e: self.answer(0))
        root.bind("<BackSpace>", lambda e: self.undo())
        root.bind("q", lambda e: root.destroy())

        self.show_image()

    def show_image(self):
        if self.i >= len(self.items):
            self.img_label.config(image="")
            self.q_label.config(text="All done!")
            return
        img = Image.open(self.items[self.i]["path"]).convert("RGB")
        img.thumbnail(max_size)
        self.tk_img = ImageTk.PhotoImage(img)
        self.img_label.config(image=self.tk_img)
        self.f, self.answers = 0, {}
        self.show_question()

    def show_question(self):
        key, kind, question = FEATURES[self.f]
        self.q_label.config(text=f"[{kind}] {question}")
        self.progress.config(
            text=f"Image {self.i + 1}/{len(self.items)}  |  Feature {self.f + 1}/{len(FEATURES)}"
        )

    def answer(self, value):
        if self.i >= len(self.items):
            return
        self.answers[FEATURES[self.f][0]] = value
        self.f += 1
        if self.f == len(FEATURES):
            item = self.items[self.i]
            append_row(self.out_csv, {
                "image_id": item["image_id"],
                "author": item["author"],
                "labeler": self.labeler,
                **self.answers,
            })
            self.i += 1
            self.show_image()
        else:
            self.show_question()

    def undo(self):
        """Go back one question on the current image."""
        if self.f > 0:
            self.f -= 1
            self.answers.pop(FEATURES[self.f][0], None)
            self.show_question()


def main():
    labeler = input("Your name: ").strip().lower()
    out_csv = ROOT / f"labels_{labeler}.csv"

    done = load_done(out_csv)
    items = [it for it in load_image_list() if it["image_id"] not in done]
    print(f"{len(done)} already labeled, {len(items)} remaining -> {out_csv.name}")

    root = tk.Tk()
    root.title("Alex vs Kelly - Feature Labeler")
    Labeler(root, items, labeler, out_csv)
    root.mainloop()


if __name__ == "__main__":
    main()