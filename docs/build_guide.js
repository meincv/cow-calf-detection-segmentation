const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  Header, Footer, AlignmentType, HeadingLevel, LevelFormat,
  BorderStyle, WidthType, ShadingType, VerticalAlign,
  PageNumber, NumberFormat, TableOfContents,
  ExternalHyperlink, PageBreak
} = require('docx');
const fs = require('fs');

// ── Colour palette ────────────────────────────────────────────────────────────
const BLUE      = "1F5C9E";
const LIGHTBLUE = "D6E4F0";
const DARKGRAY  = "333333";
const MIDGRAY   = "555555";
const ACCENT    = "E67E22";
const GREEN     = "1E8449";
const LIGHTGRAY = "F2F2F2";
const WHITE     = "FFFFFF";

// ── Shared border / cell margin helpers ──────────────────────────────────────
const thinBorder = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const allBorders = { top: thinBorder, bottom: thinBorder, left: thinBorder, right: thinBorder };
const noBorder   = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders  = { top: noBorder, bottom: noBorder, left: noBorder, right: noBorder };
const cellMargins = { top: 100, bottom: 100, left: 150, right: 150 };

// ── Page / content widths (A4, 2.5 cm margins each side) ─────────────────────
const PAGE_W   = 11906;   // A4 in DXA
const MARGIN   = 1440;    // ~2.54 cm
const CONTENT_W = PAGE_W - 2 * MARGIN;   // 9026 DXA

// ─────────────────────────────────────────────────────────────────────────────
// Helper factories
// ─────────────────────────────────────────────────────────────────────────────

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    children: [new TextRun({ text, font: "Arial", size: 32, bold: true, color: BLUE })],
    spacing: { before: 320, after: 160 },
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    children: [new TextRun({ text, font: "Arial", size: 26, bold: true, color: BLUE })],
    spacing: { before: 240, after: 120 },
  });
}

function h3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    children: [new TextRun({ text, font: "Arial", size: 24, bold: true, color: MIDGRAY })],
    spacing: { before: 180, after: 80 },
  });
}

function body(text, opts = {}) {
  return new Paragraph({
    children: [new TextRun({ text, font: "Arial", size: 22, color: DARKGRAY, ...opts })],
    spacing: { before: 60, after: 60 },
  });
}

function bodyBold(text) {
  return body(text, { bold: true });
}

function bullet(text, level = 0) {
  return new Paragraph({
    numbering: { reference: "bullets", level },
    children: [new TextRun({ text, font: "Arial", size: 22, color: DARKGRAY })],
    spacing: { before: 40, after: 40 },
  });
}

function numbered(text, level = 0) {
  return new Paragraph({
    numbering: { reference: "numbers", level },
    children: [new TextRun({ text, font: "Arial", size: 22, color: DARKGRAY })],
    spacing: { before: 40, after: 40 },
  });
}

function codeBlock(text) {
  return new Paragraph({
    children: [new TextRun({ text, font: "Courier New", size: 18, color: "1a1a2e" })],
    shading: { fill: "F0F0F0", type: ShadingType.CLEAR },
    spacing: { before: 40, after: 40 },
    indent: { left: 360, right: 360 },
    border: {
      left: { style: BorderStyle.SINGLE, size: 6, color: BLUE },
    },
  });
}

function infoBox(title, text, bgColor = LIGHTBLUE) {
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: [CONTENT_W],
    borders: { ...noBorders },
    rows: [
      new TableRow({
        children: [
          new TableCell({
            shading: { fill: bgColor, type: ShadingType.CLEAR },
            margins: { top: 140, bottom: 140, left: 200, right: 200 },
            borders: { left: { style: BorderStyle.SINGLE, size: 12, color: BLUE }, top: noBorder, bottom: noBorder, right: noBorder },
            children: [
              new Paragraph({
                children: [new TextRun({ text: title, font: "Arial", size: 22, bold: true, color: BLUE })],
                spacing: { after: 60 },
              }),
              new Paragraph({
                children: [new TextRun({ text, font: "Arial", size: 21, color: DARKGRAY })],
              }),
            ],
          }),
        ],
      }),
    ],
  });
}

function spacer(lines = 1) {
  return new Paragraph({ children: [new TextRun("")], spacing: { before: lines * 80, after: 0 } });
}

function pageBreak() {
  return new Paragraph({ children: [new PageBreak()] });
}

function twoColRow(leftText, rightText, headerRow = false) {
  const w = Math.floor(CONTENT_W / 2);
  const shade = headerRow ? BLUE : null;
  const textColor = headerRow ? WHITE : DARKGRAY;
  return new TableRow({
    children: [leftText, rightText].map(t =>
      new TableCell({
        width: { size: w, type: WidthType.DXA },
        borders: allBorders,
        margins: cellMargins,
        shading: shade ? { fill: shade, type: ShadingType.CLEAR } : undefined,
        children: [new Paragraph({
          children: [new TextRun({ text: t, font: "Arial", size: 21, bold: headerRow, color: textColor })],
        })],
      })
    ),
  });
}

function fourColRow(cells, headerRow = false) {
  const w = Math.floor(CONTENT_W / cells.length);
  const shade = headerRow ? BLUE : null;
  const textColor = headerRow ? WHITE : DARKGRAY;
  return new TableRow({
    children: cells.map(t =>
      new TableCell({
        width: { size: w, type: WidthType.DXA },
        borders: allBorders,
        margins: cellMargins,
        shading: shade ? { fill: shade, type: ShadingType.CLEAR } : undefined,
        children: [new Paragraph({
          children: [new TextRun({ text: t, font: "Arial", size: 20, bold: headerRow, color: textColor })],
        })],
      })
    ),
  });
}

function simpleTable(headers, rows) {
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: Array(headers.length).fill(Math.floor(CONTENT_W / headers.length)),
    rows: [
      fourColRow(headers, true),
      ...rows.map(r => fourColRow(r, false)),
    ],
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Document sections
// ─────────────────────────────────────────────────────────────────────────────

const titlePage = [
  spacer(4),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Cow Detection & Segmentation", font: "Arial", size: 52, bold: true, color: BLUE })],
    spacing: { before: 0, after: 120 },
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Using YOLOv11 and SAM 2", font: "Arial", size: 36, color: MIDGRAY })],
    spacing: { before: 0, after: 200 },
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: BLUE, space: 1 } },
    children: [new TextRun({ text: "", font: "Arial", size: 22 })],
    spacing: { before: 0, after: 200 },
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Student Project Guide", font: "Arial", size: 28, bold: true, color: ACCENT })],
    spacing: { before: 0, after: 120 },
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Deep Learning for Precision Livestock Farming", font: "Arial", size: 24, color: MIDGRAY, italics: true })],
    spacing: { before: 0, after: 400 },
  }),
  spacer(2),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Prerequisites: Basic Python programming  |  Introductory Machine Learning", font: "Arial", size: 20, color: MIDGRAY })],
  }),
  new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: "Tools: PyTorch 2.2+  |  Ultralytics YOLOv11  |  SAM 2  |  CVAT", font: "Arial", size: 20, color: MIDGRAY })],
    spacing: { before: 60, after: 0 },
  }),
  pageBreak(),
];

// ── Section 1: Introduction ───────────────────────────────────────────────────
const section1 = [
  h1("1. Introduction and Project Overview"),
  body("Precision livestock farming (PLF) uses sensor and imaging technology to monitor animal health, behaviour, and welfare automatically. In this project you will build a deep learning pipeline that can detect and segment individual cows in farm camera footage — a key capability for automated herd monitoring, counting, and body condition scoring."),
  spacer(),
  body("You will work with two types of camera views collected on a real farm:"),
  bullet("Top-view (overhead camera): a bird's-eye perspective of the barn, useful for counting, tracking movement, and detecting lying vs. standing behaviour."),
  bullet("Side-view (lateral camera): a profile view, useful for body condition scoring, lameness detection, and posture analysis."),
  spacer(),
  body("The project uses two state-of-the-art models:"),
  spacer(),

  simpleTable(
    ["Model", "Task", "What it learns", "Output"],
    [
      ["YOLOv11", "Object Detection", "Where cows are in the image", "Bounding boxes + confidence scores"],
      ["SAM 2", "Instance Segmentation", "Exact pixel outline of each cow", "Binary masks per cow instance"],
    ]
  ),
  spacer(),

  h2("1.1 Learning Objectives"),
  body("By the end of this project you will be able to:"),
  numbered("Extract and manage a frame dataset from video footage."),
  numbered("Use CVAT to annotate images for both object detection and instance segmentation."),
  numbered("Fine-tune a pre-trained YOLOv11 model on a custom dataset using transfer learning."),
  numbered("Fine-tune SAM 2 using labelled masks and point/box prompts."),
  numbered("Evaluate model performance using standard metrics (mAP, IoU, Dice coefficient)."),
  numbered("Organise a machine learning project for version control and reproducibility."),
  spacer(),

  h2("1.2 Deliverables"),
  infoBox("What you must submit",
    "1. GitHub repository (fork of provided code) with all code and configs committed.\n" +
    "2. Annotated dataset: CVAT-exported YOLO labels + COCO segmentation JSON in data/annotations/.\n" +
    "3. Fine-tuned YOLOv11 weights: results/detection/cow_yolo11/weights/best.pt\n" +
    "4. Fine-tuned SAM 2 checkpoint: results/segmentation/best_sam2.pth\n" +
    "5. Evaluation outputs: metric JSON files + plots in results/\n" +
    "6. Poster presentation summarising your approach, results, and discussion."),
  pageBreak(),
];

// ── Section 2: Workflow ───────────────────────────────────────────────────────
const section2 = [
  h1("2. Project Workflow"),
  body("The pipeline has six stages. Each stage is described in detail in the sections that follow."),
  spacer(),

  new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: [900, 4063, 4063],
    rows: [
      new TableRow({ children: [
        new TableCell({ width: { size: 900, type: WidthType.DXA }, borders: allBorders, margins: cellMargins, shading: { fill: BLUE, type: ShadingType.CLEAR }, verticalAlign: VerticalAlign.CENTER,
          children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Stage", font: "Arial", size: 21, bold: true, color: WHITE })] })] }),
        new TableCell({ width: { size: 4063, type: WidthType.DXA }, borders: allBorders, margins: cellMargins, shading: { fill: BLUE, type: ShadingType.CLEAR },
          children: [new Paragraph({ children: [new TextRun({ text: "Description", font: "Arial", size: 21, bold: true, color: WHITE })] })] }),
        new TableCell({ width: { size: 4063, type: WidthType.DXA }, borders: allBorders, margins: cellMargins, shading: { fill: BLUE, type: ShadingType.CLEAR },
          children: [new Paragraph({ children: [new TextRun({ text: "Script / Tool", font: "Arial", size: 21, bold: true, color: WHITE })] })] }),
      ]}),
      ...([
        ["1", "Extract frames from farm videos at 1 FPS", "src/utils/extract_frames.py"],
        ["2", "Annotate frames in CVAT (detection + segmentation)", "CVAT annotation tool"],
        ["3", "Export annotations and split dataset 70/20/10", "src/utils/dataset_split.py"],
        ["4", "Fine-tune YOLOv11 for cow detection", "src/detection/train_yolo.py"],
        ["5", "Fine-tune SAM 2 for cow segmentation", "src/segmentation/train_sam2.py"],
        ["6", "Evaluate both models and save results", "evaluate_yolo.py / evaluate_sam2.py"],
      ].map(([stage, desc, script], i) =>
        new TableRow({ children: [
          new TableCell({ width: { size: 900, type: WidthType.DXA }, borders: allBorders, margins: cellMargins, verticalAlign: VerticalAlign.CENTER,
            shading: { fill: i % 2 === 0 ? LIGHTGRAY : WHITE, type: ShadingType.CLEAR },
            children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: stage, font: "Arial", size: 22, bold: true, color: BLUE })] })] }),
          new TableCell({ width: { size: 4063, type: WidthType.DXA }, borders: allBorders, margins: cellMargins,
            shading: { fill: i % 2 === 0 ? LIGHTGRAY : WHITE, type: ShadingType.CLEAR },
            children: [new Paragraph({ children: [new TextRun({ text: desc, font: "Arial", size: 21, color: DARKGRAY })] })] }),
          new TableCell({ width: { size: 4063, type: WidthType.DXA }, borders: allBorders, margins: cellMargins,
            shading: { fill: i % 2 === 0 ? LIGHTGRAY : WHITE, type: ShadingType.CLEAR },
            children: [new Paragraph({ children: [new TextRun({ text: script, font: "Courier New", size: 19, color: "1a1a2e" })] })] }),
        ]})
      )),
    ],
  }),

  spacer(),
  h2("2.1 Data Sources"),
  body("Your instructor will provide video files from two camera types. Place them in data/raw/videos/ before running the pipeline. You will work with:"),
  bullet("Top-view videos (overhead barn camera) — file names should contain 'top' or 'overhead'"),
  bullet("Side-view videos (lateral barn camera) — file names should contain 'side' or 'lateral'"),
  spacer(),
  infoBox("Tip: Frame Rate Selection",
    "Extracting at 1 FPS from a 10-minute video gives ~600 frames. This is usually sufficient for training. " +
    "If cows barely move between frames, reduce to 0.5 FPS. If you need more diversity, increase to 2 FPS. " +
    "The script: python src/utils/extract_frames.py --fps 1 --max_frames 500"),
  pageBreak(),
];

// ── Section 3: Annotation ─────────────────────────────────────────────────────
const section3 = [
  h1("3. Data Annotation with CVAT"),

  h2("3.1 Why CVAT?"),
  body("CVAT (Computer Vision Annotation Tool) is a free, open-source, browser-based tool developed by Intel. It is widely used in both academia and industry and supports all annotation types needed for this project: bounding boxes for detection and polygon masks for segmentation. It can be used online without any installation."),
  spacer(),
  simpleTable(
    ["Feature", "CVAT", "LabelImg", "Roboflow"],
    [
      ["Free to use", "Yes", "Yes", "Limited free tier"],
      ["Segmentation support", "Yes (polygons)", "No", "Yes"],
      ["Detection support", "Yes", "Yes", "Yes"],
      ["No installation", "Yes (web)", "No", "Yes (web)"],
      ["YOLO export", "Yes", "Yes", "Yes"],
      ["COCO export", "Yes", "No", "Yes"],
      ["Team collaboration", "Yes", "No", "Paid"],
    ]
  ),
  spacer(),

  h2("3.2 Getting Started with CVAT"),
  body("CVAT is available for free at https://app.cvat.ai — you only need to create a free account."),
  spacer(),
  h3("Step-by-Step: Creating a Project"),
  numbered("Go to https://app.cvat.ai and log in."),
  numbered("Click 'Projects' in the left sidebar, then 'Create a new project'."),
  numbered("Name the project (e.g. 'Cow Detection Segmentation')."),
  numbered("Under 'Labels', click '+ Add label' and type 'cow'. Press Enter."),
  numbered("Click 'Submit & Open'. Your project is now ready."),
  spacer(),
  h3("Step-by-Step: Creating a Task and Uploading Frames"),
  numbered("Inside your project, click '+ Create new task'."),
  numbered("Name the task (e.g. 'Top-view Barn 1 - Detection')."),
  numbered("Under 'Select files', upload your extracted .jpg frames from data/frames/topview_barn1/."),
  numbered("Leave other settings as default. Click 'Submit & Open'."),
  numbered("CVAT will process the images (this may take a minute)."),
  spacer(),

  h2("3.3 Annotating Bounding Boxes (for Detection)"),
  body("Bounding boxes tell YOLO where each cow is located in the image."),
  spacer(),
  h3("How to Draw Bounding Boxes"),
  numbered("Open your task in CVAT. You will see the first frame."),
  numbered("Select the 'Rectangle' tool from the left toolbar (keyboard shortcut: R)."),
  numbered("In the label selector at the top, choose 'cow'."),
  numbered("Click and drag to draw a rectangle around a cow. Release the mouse."),
  numbered("Draw one rectangle per cow visible in the frame."),
  numbered("Press the right arrow key to move to the next frame."),
  numbered("Repeat for all frames."),
  spacer(),
  infoBox("Annotation Guidelines for Bounding Boxes",
    "Draw the box as tightly as possible around the cow's body. Include the head but you can clip slightly at the edges of the image. " +
    "If a cow is more than 50% occluded (hidden), you may skip it. " +
    "Annotate cows from both camera views consistently. " +
    "Aim for at least 300-500 annotated instances total for good results."),
  spacer(),

  h2("3.4 Annotating Polygon Masks (for Segmentation)"),
  body("Polygon masks define the exact pixel boundary of each cow, which SAM 2 uses to learn segmentation."),
  spacer(),
  h3("How to Draw Polygon Masks"),
  numbered("In the same CVAT task (or a new one), select the 'Polygon' tool from the left toolbar (keyboard shortcut: N)."),
  numbered("Choose the 'cow' label."),
  numbered("Click around the outline of a cow, placing points along its body boundary."),
  numbered("Use 10-20 points for a rough but accurate outline. You do not need pixel-perfect accuracy."),
  numbered("Double-click (or press Enter) to close the polygon."),
  numbered("You can adjust any point by clicking and dragging it."),
  numbered("Annotate all visible cows, then move to the next frame."),
  spacer(),
  infoBox("Tip: Annotate a subset of frames for segmentation",
    "Segmentation annotation is slower than bounding box annotation. " +
    "It is acceptable to annotate a subset of frames with polygon masks (e.g. 150-200 images) " +
    "while annotating all frames with bounding boxes. The SAM 2 model can generalise well from " +
    "fewer but high-quality segmentation masks."),
  spacer(),

  h2("3.5 Exporting Annotations from CVAT"),
  body("Once annotation is complete, export in the correct formats:"),
  spacer(),
  h3("Export for Detection (YOLO format)"),
  numbered("In your task, click 'Menu' (top-right three-dot menu) → 'Export task dataset'."),
  numbered("Choose format: 'YOLO 1.1'."),
  numbered("Check 'Save images' if you want CVAT to include the images in the ZIP."),
  numbered("Click 'Export'. Download the ZIP file."),
  numbered("Unzip and copy the .txt label files to data/annotations/detection/."),
  spacer(),
  h3("Export for Segmentation (COCO format)"),
  numbered("In your task, click 'Menu' → 'Export task dataset'."),
  numbered("Choose format: 'COCO 1.0'."),
  numbered("Click 'Export'. Download the ZIP file."),
  numbered("Unzip and copy instances_default.json to data/annotations/segmentation/train_coco.json."),
  numbered("Repeat for val and test splits, naming them val_coco.json and test_coco.json."),
  spacer(),
  infoBox("Important: File naming",
    "YOLO label files must have the same stem (filename without extension) as the image files. " +
    "For example, frame_000001.jpg must have a label file frame_000001.txt. " +
    "CVAT handles this automatically when you export YOLO format."),
  pageBreak(),
];

// ── Section 4: Transfer Learning ─────────────────────────────────────────────
const section4 = [
  h1("4. Transfer Learning: Fine-Tuning Pre-Trained Models"),

  h2("4.1 What is Transfer Learning?"),
  body("Training a deep neural network from scratch requires millions of labelled images and days of compute time. Transfer learning solves this: we start from a model already trained on a large dataset (e.g. COCO with 80 object categories and 330,000 images) and adapt it to our specific task (cow detection) with a much smaller dataset."),
  spacer(),
  body("The intuition is that the early layers of a deep network learn universal visual features — edges, textures, corners — that are useful for any visual task. Only the later layers need to be re-trained for the new class. This is called fine-tuning."),
  spacer(),
  simpleTable(
    ["Approach", "Data needed", "Compute time", "When to use"],
    [
      ["Train from scratch", "100,000+ images", "Days/weeks", "Large novel domains"],
      ["Feature extraction (frozen)", "500+ images", "Hours", "Very small datasets"],
      ["Fine-tuning (recommended)", "1,000-10,000 images", "Hours", "Most custom tasks"],
    ]
  ),
  spacer(),

  h2("4.2 Introduction to YOLOv11"),
  body("YOLO (You Only Look Once) is the leading family of real-time object detectors. YOLOv11, released by Ultralytics in late 2024, is the latest version. It uses a single neural network to predict bounding boxes and class probabilities in one forward pass, making it extremely fast."),
  spacer(),
  h3("YOLOv11 Architecture"),
  body("YOLOv11 consists of three components:"),
  bullet("Backbone: Extracts multi-scale feature maps from the image. Uses C3k2 blocks and the SPPF module."),
  bullet("Neck: Combines features from different scales using a Path Aggregation Network (PAN). Helps detect cows of different sizes."),
  bullet("Head: Predicts bounding boxes, confidence scores, and class labels at multiple scales."),
  spacer(),
  body("YOLOv11 comes in five sizes. For this project, the medium model (yolo11m.pt) is recommended:"),
  spacer(),
  simpleTable(
    ["Model", "Parameters", "mAP COCO", "Speed", "Recommended for"],
    [
      ["YOLOv11n (nano)", "2.6M", "39.5", "Fastest", "Edge devices"],
      ["YOLOv11s (small)", "9.4M", "47.0", "Fast", "Limited GPU memory"],
      ["YOLOv11m (medium)", "20.1M", "51.5", "Balanced", "This project (default)"],
      ["YOLOv11l (large)", "25.3M", "53.4", "Slower", "More data available"],
      ["YOLOv11x (xlarge)", "56.9M", "54.7", "Slowest", "Maximum accuracy"],
    ]
  ),
  spacer(),

  h3("Fine-Tuning YOLOv11 — Key Concepts"),
  body("When you run train_yolo.py, the following happens:"),
  numbered("The pre-trained yolo11m.pt weights are loaded (downloaded automatically if not cached)."),
  numbered("The model's final detection head is adapted to predict only 1 class (cow) instead of 80 COCO classes."),
  numbered("All layers are trainable, but the learning rate is low (1e-3) to preserve existing knowledge."),
  numbered("The AdamW optimizer with cosine learning rate decay updates all weights over 100 epochs."),
  numbered("Data augmentation (mosaic, flipping, colour jitter) is applied automatically to prevent overfitting."),
  spacer(),
  codeBlock("python src/detection/train_yolo.py \\"),
  codeBlock("    --config  configs/yolo_config.yaml \\"),
  codeBlock("    --model   yolo11m.pt               \\"),
  codeBlock("    --epochs  100                      \\"),
  codeBlock("    --imgsz   640                      \\"),
  codeBlock("    --batch   16                       \\"),
  codeBlock("    --device  0"),
  spacer(),

  h2("4.3 Introduction to SAM 2"),
  body("SAM 2 (Segment Anything Model 2) is a foundation model developed by Meta AI Research, released in 2024. It was trained on 11 million images and 1.1 billion masks, giving it the ability to segment virtually any object when given a prompt (a point, a box, or a mask)."),
  spacer(),
  h3("How SAM 2 Works"),
  body("SAM 2 has four components:"),
  bullet("Image Encoder (Hiera backbone): Converts the input image into a rich feature embedding. This is the largest and most computationally expensive part. We freeze it during early training."),
  bullet("Prompt Encoder: Encodes the user-provided prompts — points, boxes, or mask hints — into an embedding that SAM 2 can condition on."),
  bullet("Mask Decoder: Combines image and prompt embeddings to produce one or more candidate masks with quality scores."),
  bullet("Memory Module (SAM 2 specific): Enables tracking objects across video frames using a memory bank. Not used in image-only training."),
  spacer(),
  h3("Fine-Tuning SAM 2 — Key Concepts"),
  body("The fine-tuning strategy used in train_sam2.py:"),
  numbered("Phase 1 (epochs 1-10): The image encoder is frozen. Only the mask decoder and prompt encoder are trained. This is fast and prevents catastrophic forgetting."),
  numbered("Phase 2 (epochs 11+): The image encoder is unfrozen with a 10x lower learning rate. All components are trained together."),
  numbered("Loss: Combined BCE (Binary Cross-Entropy) + Dice loss, which works well for binary segmentation tasks."),
  numbered("Prompts: During training, N random foreground points are sampled from each ground-truth mask and used as point prompts, simulating what a user would click."),
  spacer(),
  codeBlock("python src/segmentation/train_sam2.py \\"),
  codeBlock("    --config configs/sam2_config.yaml  \\"),
  codeBlock("    --epochs 50                        \\"),
  codeBlock("    --device cuda:0"),
  spacer(),

  h2("4.4 The Combined Pipeline"),
  body("After training both models, you can run an automated detection + segmentation pipeline:"),
  numbered("YOLOv11 detects all cows in a frame and returns bounding boxes."),
  numbered("Each bounding box is passed to SAM 2 as a box prompt."),
  numbered("SAM 2 produces a precise pixel-level mask for each detected cow."),
  numbered("The result: both the location (box) and exact shape (mask) of every cow."),
  spacer(),
  codeBlock("python src/segmentation/predict_sam2.py \\"),
  codeBlock("    --checkpoint results/segmentation/best_sam2.pth \\"),
  codeBlock("    --image      data/frames/test/frame_000050.jpg  \\"),
  codeBlock("    --prompt_mode box                               \\"),
  codeBlock("    --yolo_weights results/detection/cow_yolo11/weights/best.pt"),
  pageBreak(),
];

// ── Section 5: Evaluation ─────────────────────────────────────────────────────
const section5 = [
  h1("5. Evaluating Model Performance"),

  h2("5.1 Detection Metrics (YOLOv11)"),

  h3("Intersection over Union (IoU)"),
  body("IoU measures the overlap between a predicted bounding box and the ground-truth box. It is the fundamental building block of all detection metrics:"),
  body("IoU = Area of Overlap / Area of Union"),
  body("A prediction is considered correct if IoU >= 0.5 (standard threshold). An IoU of 1.0 means a perfect match."),
  spacer(),

  h3("Precision and Recall"),
  body("Precision: Of all the cows the model predicted, what fraction were actually cows? High precision means few false positives."),
  body("Recall: Of all the actual cows in the images, what fraction did the model find? High recall means few false negatives."),
  body("F1 Score: The harmonic mean of precision and recall. A single balanced metric."),
  spacer(),

  h3("Mean Average Precision (mAP)"),
  body("mAP is the primary benchmark metric for object detection. It summarises the precision-recall trade-off across different confidence thresholds:"),
  bullet("mAP@50: Average precision at IoU threshold 0.50. This is the most commonly reported metric."),
  bullet("mAP@50-95: Average precision averaged over IoU thresholds from 0.50 to 0.95 (step 0.05). This is stricter and measures localisation quality more precisely."),
  spacer(),

  simpleTable(
    ["Metric", "Good range", "Interpretation"],
    [
      ["mAP@50", "> 0.80", "Model reliably finds cows"],
      ["mAP@50-95", "> 0.55", "Boxes are tightly fitted"],
      ["Precision", "> 0.85", "Low false positive rate"],
      ["Recall", "> 0.80", "Low false negative rate"],
      ["F1", "> 0.82", "Good precision-recall balance"],
    ]
  ),
  spacer(),

  h2("5.2 Segmentation Metrics (SAM 2)"),

  h3("Intersection over Union (Mask IoU)"),
  body("The same IoU formula applied at pixel level: the ratio of overlapping pixels between predicted mask and ground-truth mask to their union. Mean IoU (mIoU) is averaged across all instances."),
  spacer(),

  h3("Dice Coefficient (F1 for Masks)"),
  body("Dice = 2 * |A ∩ B| / (|A| + |B|), where A is the predicted mask and B is the ground truth. It is closely related to IoU but penalises large masks less harshly. Values above 0.85 indicate excellent segmentation."),
  spacer(),

  simpleTable(
    ["Metric", "Good range", "Interpretation"],
    [
      ["Mean IoU", "> 0.75", "Masks cover most of the cow"],
      ["Dice coefficient", "> 0.85", "High mask quality"],
      ["IoU > 0.5 (%)", "> 85%", "Most instances well-segmented"],
      ["IoU > 0.75 (%)", "> 65%", "Most instances precisely segmented"],
    ]
  ),
  spacer(),

  h2("5.3 Running Evaluation"),
  body("After training, run the evaluation scripts to generate all metrics and plots:"),
  spacer(),
  codeBlock("# Evaluate detection"),
  codeBlock("python src/detection/evaluate_yolo.py \\"),
  codeBlock("    --weights results/detection/cow_yolo11/weights/best.pt \\"),
  codeBlock("    --split   test"),
  spacer(),
  codeBlock("# Evaluate segmentation"),
  codeBlock("python src/segmentation/evaluate_sam2.py \\"),
  codeBlock("    --checkpoint results/segmentation/best_sam2.pth \\"),
  codeBlock("    --split      test"),
  spacer(),
  body("The scripts automatically save to results/:"),
  bullet("metrics_summary.json — all metrics as a JSON file"),
  bullet("metrics_bar_chart.png — bar chart of key metrics"),
  bullet("iou_distribution.png — histogram of per-image IoU scores (segmentation)"),
  bullet("Confusion matrix, PR curve — generated by Ultralytics YOLO automatically"),
  spacer(),

  h2("5.4 Understanding Your Results"),
  infoBox("Common Issues and Fixes",
    "Low recall (missing cows): Increase training epochs, lower confidence threshold (--conf 0.15), or add more training data.\n\n" +
    "Low precision (false positives): Increase confidence threshold (--conf 0.35), improve annotation quality.\n\n" +
    "Low mask IoU but high detection mAP: The masks are inaccurate but boxes are good. Improve segmentation annotations or train SAM 2 for more epochs.\n\n" +
    "Loss not decreasing: Reduce learning rate (lr0=5e-4), check that label files are correctly formatted."),
  pageBreak(),
];

// ── Section 6: GitHub Setup ───────────────────────────────────────────────────
const section6 = [
  h1("6. Setting Up Your GitHub Repository"),

  h2("6.1 Fork and Clone"),
  body("Your instructor will share the base repository URL. You will fork it (create your own copy) and clone it to your computer."),
  spacer(),
  numbered("Go to the repository page on GitHub and click 'Fork' (top-right). This creates your own copy under your GitHub account."),
  numbered("On your fork, click the green 'Code' button and copy the HTTPS URL."),
  numbered("Open a terminal and run:"),
  codeBlock("git clone https://github.com/<your-username>/cow-detection-segmentation.git"),
  codeBlock("cd cow-detection-segmentation"),
  spacer(),

  h2("6.2 Create a Virtual Environment"),
  codeBlock("python -m venv venv"),
  codeBlock("source venv/bin/activate        # Mac/Linux"),
  codeBlock("venv\\Scripts\\activate           # Windows"),
  codeBlock("pip install -r requirements.txt"),
  spacer(),
  body("SAM 2 must be installed separately from its GitHub repository:"),
  codeBlock("pip install git+https://github.com/facebookresearch/sam2.git"),
  spacer(),

  h2("6.3 Git Workflow During the Project"),
  body("Commit your work regularly. A good rule: commit after each significant step."),
  spacer(),
  codeBlock("git add data/annotations/          # Stage annotation files"),
  codeBlock("git add configs/                   # Stage config changes"),
  codeBlock("git commit -m 'Add CVAT annotations for topview_barn1'"),
  codeBlock("git push origin main"),
  spacer(),
  body("After training, commit your results:"),
  codeBlock("git add results/detection/eval_test/"),
  codeBlock("git add results/segmentation/eval/"),
  codeBlock("git add results/detection/cow_yolo11/weights/best.pt"),
  codeBlock("git commit -m 'Add evaluation results and best model weights'"),
  codeBlock("git push origin main"),
  spacer(),
  infoBox("What NOT to commit",
    "The .gitignore file already excludes large files. Never manually commit:\n" +
    "- Raw video files (data/raw/videos/)\n" +
    "- Extracted frame images (data/frames/**/*.jpg)\n" +
    "- Intermediate checkpoints (checkpoint_epoch*.pth)\n" +
    "- Virtual environment folder (venv/)"),
  pageBreak(),
];

// ── Section 7: Poster ─────────────────────────────────────────────────────────
const section7 = [
  h1("7. Poster Presentation Guidelines"),

  h2("7.1 Structure"),
  body("Your A0 poster should tell the complete story of your project. Include the following sections:"),
  spacer(),
  simpleTable(
    ["Section", "Content", "Approx. size"],
    [
      ["Title & Authors", "Project title, your name, institution, date", "10%"],
      ["Introduction", "Problem statement, why PLF matters, your goal", "15%"],
      ["Data & Annotation", "Dataset stats, camera views, annotation approach, sample images", "20%"],
      ["Methods", "YOLOv11 architecture overview, SAM 2 fine-tuning approach, pipeline diagram", "20%"],
      ["Results", "mAP, IoU/Dice tables, training curves, qualitative examples", "25%"],
      ["Conclusion", "Key findings, limitations, future work", "10%"],
    ]
  ),
  spacer(),

  h2("7.2 Visual Elements to Include"),
  bullet("Sample annotated frames from both camera views (top-view and side-view)."),
  bullet("A pipeline diagram showing the flow from video to detection to segmentation."),
  bullet("Training loss and mAP curves from YOLO training."),
  bullet("SAM 2 training IoU curve."),
  bullet("Qualitative results: at least 4-6 images showing predicted boxes and masks."),
  bullet("A metrics comparison table (your results vs. baseline COCO pre-trained performance)."),
  spacer(),

  h2("7.3 Key Questions to Address"),
  bullet("How many images did you annotate, and how did you split them?"),
  bullet("Which camera view (top or side) gave better detection results, and why?"),
  bullet("What was the hardest challenge in annotation or training?"),
  bullet("How would you improve the pipeline if given more time or data?"),
  pageBreak(),
];

// ── Section 8: Troubleshooting ────────────────────────────────────────────────
const section8 = [
  h1("8. Troubleshooting and FAQ"),

  h2("8.1 Common Errors"),

  h3("CUDA out of memory"),
  body("Reduce batch size in the training command (--batch 8 or --batch 4). For SAM 2, reduce batch_size in configs/sam2_config.yaml to 2."),
  spacer(),

  h3("ultralytics / sam2 not found"),
  body("Make sure your virtual environment is activated and run:"),
  codeBlock("pip install ultralytics"),
  codeBlock("pip install git+https://github.com/facebookresearch/sam2.git"),
  spacer(),

  h3("No images found in data/frames/"),
  body("Run the frame extraction script first: python src/utils/extract_frames.py --video_dir data/raw/videos --output_dir data/frames --fps 1"),
  spacer(),

  h3("YOLO training mAP stays near 0"),
  body("Check that your YOLO .txt label files are correctly formatted (class_id cx cy w h, all normalised 0-1) and that configs/yolo_config.yaml points to the correct data paths."),
  spacer(),

  h3("SAM 2 loss is NaN"),
  body("Set mixed_precision: false in configs/sam2_config.yaml, reduce learning rate to 5e-5, and reduce batch size."),
  spacer(),

  h2("8.2 Hardware Recommendations"),
  simpleTable(
    ["Component", "Minimum", "Recommended"],
    [
      ["GPU", "NVIDIA 8 GB (RTX 3070)", "NVIDIA 16+ GB (RTX 3090 / A100)"],
      ["RAM", "16 GB", "32 GB"],
      ["Storage", "50 GB free", "100+ GB free"],
      ["Python", "3.10", "3.11"],
      ["PyTorch", "2.0", "2.2+"],
      ["CUDA", "11.8", "12.1+"],
    ]
  ),
  spacer(),
  infoBox("No GPU? Use Google Colab",
    "If you do not have access to a GPU, Google Colab (colab.research.google.com) provides free T4 GPU access. " +
    "Upload this project to your Google Drive, mount it in Colab, and run the training scripts there. " +
    "Training YOLOv11m for 100 epochs takes approximately 30-60 minutes on a T4 GPU with 500 images."),
  spacer(),

  h2("8.3 Annotation Quality Checklist"),
  body("Before training, verify your annotations:"),
  numbered("Every cow in a frame has a bounding box. No cows are missed."),
  numbered("Boxes are tight — not too large (including background) or too small (clipping the cow)."),
  numbered("Polygon masks trace the actual body outline, not the bounding box."),
  numbered("YOLO .txt files have 5 values per line: class_id cx cy w h"),
  numbered("COCO JSON has 'segmentation' field as a list of polygon coordinates."),
  numbered("The number of YOLO label files roughly equals the number of annotated frame images."),
];

// ─────────────────────────────────────────────────────────────────────────────
// Assemble document
// ─────────────────────────────────────────────────────────────────────────────

const allChildren = [
  ...titlePage,
  ...section1,
  ...section2,
  ...section3,
  ...section4,
  ...section5,
  ...section6,
  ...section7,
  ...section8,
];

const doc = new Document({
  numbering: {
    config: [
      {
        reference: "bullets",
        levels: [{
          level: 0, format: LevelFormat.BULLET, text: "\u2022",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }, {
          level: 1, format: LevelFormat.BULLET, text: "\u25E6",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 1080, hanging: 360 } } },
        }],
      },
      {
        reference: "numbers",
        levels: [{
          level: 0, format: LevelFormat.DECIMAL, text: "%1.",
          alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } },
        }],
      },
    ],
  },
  styles: {
    default: {
      document: { run: { font: "Arial", size: 22 } },
    },
    paragraphStyles: [
      {
        id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run:       { size: 32, bold: true, font: "Arial", color: BLUE },
        paragraph: { spacing: { before: 320, after: 160 }, outlineLevel: 0 },
      },
      {
        id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run:       { size: 26, bold: true, font: "Arial", color: BLUE },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 1 },
      },
      {
        id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run:       { size: 24, bold: true, font: "Arial", color: MIDGRAY },
        paragraph: { spacing: { before: 180, after: 80 }, outlineLevel: 2 },
      },
    ],
  },
  sections: [{
    properties: {
      page: {
        size:   { width: PAGE_W, height: 16838 },
        margin: { top: MARGIN, right: MARGIN, bottom: MARGIN, left: MARGIN },
      },
    },
    headers: {
      default: new Header({
        children: [
          new Paragraph({
            children: [
              new TextRun({ text: "Cow Detection & Segmentation — Student Guide", font: "Arial", size: 18, color: MIDGRAY }),
            ],
            border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: BLUE, space: 1 } },
          }),
        ],
      }),
    },
    footers: {
      default: new Footer({
        children: [
          new Paragraph({
            alignment: AlignmentType.RIGHT,
            children: [
              new TextRun({ text: "Page ", font: "Arial", size: 18, color: MIDGRAY }),
              new TextRun({ children: [PageNumber.CURRENT], font: "Arial", size: 18, color: MIDGRAY }),
              new TextRun({ text: " of ", font: "Arial", size: 18, color: MIDGRAY }),
              new TextRun({ children: [PageNumber.TOTAL_PAGES], font: "Arial", size: 18, color: MIDGRAY }),
            ],
            border: { top: { style: BorderStyle.SINGLE, size: 4, color: BLUE, space: 1 } },
          }),
        ],
      }),
    },
    children: allChildren,
  }],
});

Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync('/home/claude/cow_project/docs/Cow_Detection_Segmentation_Guide.docx', buffer);
  console.log('✓ Document written successfully.');
});
