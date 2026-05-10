const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  HeadingLevel, AlignmentType, BorderStyle, WidthType, ShadingType,
  LevelFormat, PageBreak, TabStopType, TabStopPosition
} = require('docx');
const fs = require('fs');

// ── Helpers ──────────────────────────────────────────────────────────

const BLUE       = "1F4E79";
const LIGHTBLUE  = "D6E4F0";
const MIDBLUE    = "2E75B6";
const DARKGRAY   = "404040";
const CODEBG     = "F2F2F2";
const ACCENT     = "C55A11";
const GREEN      = "375623";
const GREENBG    = "E2EFDA";

const border1 = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders  = { top: border1, bottom: border1, left: border1, right: border1 };
const noBorder = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: noBorder, bottom: noBorder, left: noBorder, right: noBorder };

function h1(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    spacing: { before: 400, after: 200 },
    children: [new TextRun({ text, bold: true, size: 36, color: BLUE, font: "Arial" })]
  });
}

function h2(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_2,
    spacing: { before: 300, after: 160 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: MIDBLUE, space: 4 } },
    children: [new TextRun({ text, bold: true, size: 28, color: MIDBLUE, font: "Arial" })]
  });
}

function h3(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_3,
    spacing: { before: 240, after: 120 },
    children: [new TextRun({ text, bold: true, size: 24, color: ACCENT, font: "Arial" })]
  });
}

function p(runs) {
  if (typeof runs === 'string') {
    runs = [new TextRun({ text: runs, size: 22, font: "Arial", color: DARKGRAY })];
  }
  return new Paragraph({ spacing: { after: 160 }, children: runs });
}

function bold(text, color) {
  return new TextRun({ text, bold: true, size: 22, font: "Arial", color: color || DARKGRAY });
}

function normal(text) {
  return new TextRun({ text, size: 22, font: "Arial", color: DARKGRAY });
}

function italic(text) {
  return new TextRun({ text, italics: true, size: 22, font: "Arial", color: DARKGRAY });
}

function code(text) {
  return new TextRun({ text, font: "Courier New", size: 20, color: "8B0000", shading: { type: ShadingType.CLEAR, fill: CODEBG } });
}

function bullet(runs, level) {
  if (typeof runs === 'string') runs = [new TextRun({ text: runs, size: 22, font: "Arial", color: DARKGRAY })];
  return new Paragraph({
    numbering: { reference: "bullets", level: level || 0 },
    spacing: { after: 100 },
    children: runs
  });
}

function numbered(runs, level) {
  if (typeof runs === 'string') runs = [new TextRun({ text: runs, size: 22, font: "Arial", color: DARKGRAY })];
  return new Paragraph({
    numbering: { reference: "numbers", level: level || 0 },
    spacing: { after: 100 },
    children: runs
  });
}

function pageBreak() {
  return new Paragraph({ children: [new PageBreak()] });
}

function spacer() {
  return new Paragraph({ spacing: { after: 120 }, children: [new TextRun("")] });
}

function codeBlock(lines) {
  return lines.map((line, i) => new Paragraph({
    spacing: { after: 0, before: i === 0 ? 100 : 0 },
    shading: { type: ShadingType.CLEAR, fill: "F5F5F5" },
    border: i === 0 ? { top: border1, left: border1, right: border1 } :
            i === lines.length - 1 ? { bottom: border1, left: border1, right: border1 } :
            { left: border1, right: border1 },
    indent: { left: 360 },
    children: [new TextRun({ text: line || " ", font: "Courier New", size: 18, color: "1a1a2e" })]
  }));
}

function infoBox(title, bodyParagraphs, bg, borderColor) {
  const rows = [
    new TableRow({
      children: [new TableCell({
        borders,
        shading: { type: ShadingType.CLEAR, fill: borderColor || MIDBLUE },
        width: { size: 9360, type: WidthType.DXA },
        margins: { top: 80, bottom: 80, left: 160, right: 160 },
        children: [new Paragraph({ children: [new TextRun({ text: title, bold: true, size: 22, font: "Arial", color: "FFFFFF" })] })]
      })]
    }),
    new TableRow({
      children: [new TableCell({
        borders,
        shading: { type: ShadingType.CLEAR, fill: bg || LIGHTBLUE },
        width: { size: 9360, type: WidthType.DXA },
        margins: { top: 120, bottom: 120, left: 200, right: 200 },
        children: bodyParagraphs
      })]
    })
  ];
  return new Table({ width: { size: 9360, type: WidthType.DXA }, columnWidths: [9360], rows });
}

function twoColTable(rows, headers, col1w, col2w) {
  col1w = col1w || 3120;
  col2w = col2w || 6240;
  const tableRows = [];
  if (headers) {
    tableRows.push(new TableRow({
      children: [
        new TableCell({
          borders, shading: { type: ShadingType.CLEAR, fill: MIDBLUE },
          width: { size: col1w, type: WidthType.DXA },
          margins: { top: 80, bottom: 80, left: 120, right: 120 },
          children: [new Paragraph({ children: [new TextRun({ text: headers[0], bold: true, size: 20, font: "Arial", color: "FFFFFF" })] })]
        }),
        new TableCell({
          borders, shading: { type: ShadingType.CLEAR, fill: MIDBLUE },
          width: { size: col2w, type: WidthType.DXA },
          margins: { top: 80, bottom: 80, left: 120, right: 120 },
          children: [new Paragraph({ children: [new TextRun({ text: headers[1], bold: true, size: 20, font: "Arial", color: "FFFFFF" })] })]
        })
      ]
    }));
  }
  rows.forEach((row, ri) => {
    const fill = ri % 2 === 0 ? "FFFFFF" : "F7FBFF";
    tableRows.push(new TableRow({
      children: [
        new TableCell({
          borders, shading: { type: ShadingType.CLEAR, fill },
          width: { size: col1w, type: WidthType.DXA },
          margins: { top: 80, bottom: 80, left: 120, right: 120 },
          children: [new Paragraph({ children: [new TextRun({ text: row[0], bold: row[2], size: 20, font: row[3] || "Arial", color: row[4] || DARKGRAY })] })]
        }),
        new TableCell({
          borders, shading: { type: ShadingType.CLEAR, fill },
          width: { size: col2w, type: WidthType.DXA },
          margins: { top: 80, bottom: 80, left: 120, right: 120 },
          children: [new Paragraph({ children: [new TextRun({ text: row[1], size: 20, font: "Arial", color: DARKGRAY })] })]
        })
      ]
    }));
  });
  return new Table({ width: { size: 9360, type: WidthType.DXA }, columnWidths: [col1w, col2w], rows: tableRows });
}

// ── Cover page ────────────────────────────────────────────────────────

function coverPage() {
  return [
    new Paragraph({ spacing: { before: 1800, after: 200 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "DEEP LEARNING PROJECT", size: 28, bold: true, font: "Arial", color: MIDBLUE, allCaps: true, characterSpacing: 100 })] }),
    new Paragraph({ spacing: { after: 400 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "Dynamic Path Planning", size: 64, bold: true, font: "Arial", color: BLUE })] }),
    new Paragraph({ spacing: { after: 200 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "in Dynamic Environments", size: 48, bold: false, font: "Arial", color: MIDBLUE })] }),
    new Paragraph({ spacing: { after: 600 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "via Occupancy Grid Prediction using ConvLSTM", size: 32, italics: true, font: "Arial", color: ACCENT })] }),
    new Paragraph({ spacing: { before: 200, after: 600 }, alignment: AlignmentType.CENTER, border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: MIDBLUE, space: 1 } },
      children: [new TextRun("")] }),
    new Paragraph({ spacing: { before: 400, after: 100 }, alignment: AlignmentType.CENTER,
      children: [new TextRun({ text: "A complete technical reference — from problem statement to architecture", size: 22, italics: true, font: "Arial", color: DARKGRAY })] }),
    pageBreak()
  ];
}

// ── TABLE OF CONTENTS placeholder ────────────────────────────────────

function tocPage() {
  return [
    h1("Table of Contents"),
    ...[
      ["1.", "Problem Statement", "3"],
      ["2.", "Why This Is Hard: The Challenge of Dynamic Environments", "4"],
      ["3.", "Our Approach: Predict, Then Plan", "5"],
      ["4.", "Data Generation — How We Build the Training Set", "6"],
      ["5.", "The Deep Learning Model — Architecture Deep Dive", "9"],
      ["6.", "The ConvLSTM Cell — Inside the Core Building Block", "11"],
      ["7.", "Training — What the Model Learns and How", "15"],
      ["8.", "The Loss Function — How We Measure Error", "17"],
      ["9.", "Planning on Top of Predictions", "19"],
      ["10.", "Evaluation — How We Know It Works", "21"],
      ["11.", "The Full Pipeline — Everything Together", "23"],
      ["12.", "Key Numbers & Facts (Quick Reference for Quiz)", "24"],
    ].map(([num, title, pg]) =>
      new Paragraph({ spacing: { after: 80 },
        tabStops: [{ type: TabStopType.RIGHT, position: 9000, leader: TabStopType.DOT }],
        children: [
          new TextRun({ text: `${num}  ${title}`, size: 22, font: "Arial", color: DARKGRAY }),
          new TextRun({ text: `\t${pg}`, size: 22, font: "Arial", color: DARKGRAY })
        ]
      })
    ),
    pageBreak()
  ];
}

// ── SECTION 1: Problem Statement ─────────────────────────────────────

function section1() {
  return [
    h1("1. Problem Statement"),
    p([bold("What is path planning? "), normal("Path planning is the task of finding a route for a robot (or any agent) from a starting point to a goal, while avoiding obstacles. Think of it like navigating through a crowd — you need to get from point A to point B without bumping into anyone.")]),
    spacer(),
    p([bold("What makes it dynamic? "), normal("In a static environment, obstacles do not move — you plan once and follow the path. In a "), bold("dynamic environment"), normal(", obstacles move — people walk, cars drive, drones fly. A path that was safe one second ago might be blocked the next.")]),
    spacer(),
    p("The formal problem we are solving is:"),
    spacer(),
    infoBox("Problem Statement", [
      new Paragraph({ spacing: { after: 100 }, children: [new TextRun({ text: "Given a sequence of past occupancy grid maps showing where obstacles currently are and have been, predict where obstacles will be in the future, and use those predictions to plan a collision-free path to the goal.", size: 22, font: "Arial", italics: true, color: DARKGRAY })] }),
    ], LIGHTBLUE, MIDBLUE),
    spacer(),
    h2("What is an Occupancy Grid?"),
    p("An occupancy grid is a 2D map of the environment divided into cells (like a chessboard). Each cell holds a value:"),
    bullet([bold("1 (occupied): "), normal("an obstacle is present in this cell")]),
    bullet([bold("0 (free): "), normal("this cell is empty and safe to enter")]),
    spacer(),
    p([normal("In our project the grid is "), bold("64 × 64 cells"), normal(". Each cell is a pixel in a binary image. The entire environment at one moment in time is captured as a single 64×64 grid of 0s and 1s.")]),
    spacer(),
    p([bold("Over time"), normal(", we get a sequence of these grids — like frames of a black-and-white video. Obstacles move from frame to frame, leaving trails that reveal their motion patterns.")]),
    spacer(),
    twoColTable([
      ["Grid size", "64 × 64 cells"],
      ["Cell value", "0 = free, 1 = occupied"],
      ["Number of obstacles", "8 dynamic obstacles"],
      ["Obstacle shape", "Circular, radius = 2 cells"],
      ["Max obstacle speed", "1.5 cells per timestep"],
      ["Motion patterns", "Linear, Sinusoidal, Random Walk"],
    ], ["Parameter", "Value"], 3500, 5860),
    pageBreak()
  ];
}

// ── SECTION 2: Why Hard ───────────────────────────────────────────────

function section2() {
  return [
    h1("2. Why This Is Hard: The Challenge of Dynamic Environments"),
    p("A common beginner question is: why not just use a classical planner like A* and replan every frame?"),
    spacer(),
    h2("The Problem with Reactive Replanning"),
    p("If you only look at the current frame and replan, you have no information about where an obstacle is going. The planner might route you directly into the path of a fast-moving obstacle because it looks clear right now."),
    spacer(),
    infoBox("Analogy", [
      new Paragraph({ children: [new TextRun({ text: "Imagine crossing a road by only looking at the current position of cars — never their speed or direction. You would step out thinking it is safe, then get hit by the car that was still 10 metres away. You need to predict where the car will be by the time you reach that point.", size: 22, font: "Arial", color: DARKGRAY, italics: true })] })
    ], GREENBG, GREEN),
    spacer(),
    h2("Why Not Reinforcement Learning?"),
    p("Reinforcement Learning (RL) trains an agent by letting it take actions and receive rewards. It could work here, but it has disadvantages for this setting:"),
    bullet("RL training is unstable and requires millions of environment interactions"),
    bullet("The reward function is hard to design correctly"),
    bullet("RL agents are black boxes — hard to interpret what they learned"),
    bullet("The project requirement explicitly asks for supervised deep learning"),
    spacer(),
    h2("Our Solution: Predict the Future"),
    p([bold("Key insight: "), normal("instead of reacting to the current state, use a deep learning model to predict what the occupancy grid will look like in the next 5 timesteps, and plan through those predicted-safe zones.")]),
    spacer(),
    p("This transforms the problem into two clean, well-defined sub-problems:"),
    numbered([bold("Prediction: "), normal("Given the last 5 occupancy grids, predict the next 5 occupancy grids. (Supervised learning problem — ground truth is available)")]),
    numbered([bold("Planning: "), normal("Given predicted future occupancy maps, find a path that avoids occupied cells across all those future frames. (Classical algorithms work perfectly here)")]),
    pageBreak()
  ];
}

// ── SECTION 3: Approach ───────────────────────────────────────────────

function section3() {
  return [
    h1("3. Our Approach: Predict, Then Plan"),
    p("The full pipeline works in 5 stages:"),
    spacer(),
    ...codeBlock([
      "STAGE 1:  Input sequence of T=5 past occupancy grids  [64×64 each]",
      "           ↓",
      "STAGE 2:  ConvLSTM model predicts N=5 future grids",
      "           ↓",
      "STAGE 3:  CostMapHead CNN fuses predictions into one cost map",
      "           ↓",
      "STAGE 4:  UncertaintyFilter inflates cost in uncertain zones (MC Dropout)",
      "           ↓",
      "STAGE 5:  A* Planner finds path through low-cost regions",
      "           ↓",
      "OUTPUT:   Smooth collision-free path to goal",
    ]),
    spacer(),
    h2("Why This Division Works"),
    p("Separating prediction from planning gives us modularity. We can improve the prediction model independently from the planner, swap the planner for a different algorithm (RRT*, Dijkstra), or replace the cost head with a different fusion strategy — all without breaking the rest."),
    spacer(),
    twoColTable([
      ["Prediction model (ConvLSTM)", "Trained with supervised learning; needs labelled data"],
      ["Cost map head (CNN)", "Converts soft probabilities into planner-friendly cost values"],
      ["Uncertainty filter (MC Dropout)", "Quantifies model confidence; inflates cost where unsure"],
      ["A* planner", "Classical algorithm; no learning required; always finds optimal path"],
      ["Path smoother (Spline)", "Smooths jagged waypoints into a continuous trajectory"],
    ], ["Component", "Role"], 3500, 5860),
    pageBreak()
  ];
}

// ── SECTION 4: Data Generation ────────────────────────────────────────

function section4() {
  return [
    h1("4. Data Generation — How We Build the Training Set"),
    p("Because we are doing supervised learning, we need labelled examples. Each example consists of:"),
    bullet([bold("Input X: "), normal("5 consecutive occupancy grids (the past)")]),
    bullet([bold("Label Y: "), normal("the next 5 occupancy grids immediately after X (the future we want to predict)")]),
    spacer(),
    p("We generate this data ourselves using a simulator we wrote from scratch."),
    spacer(),
    h2("The Simulator (env_simulator.py)"),
    p("The simulator creates a 64×64 grid world and places 8 moving obstacles in it. Every call to step() advances time by one unit and returns the new occupancy grid."),
    spacer(),
    h3("The Three Motion Patterns"),
    p("Each obstacle is randomly assigned one of three motion patterns:"),
    spacer(),
    twoColTable([
      ["Linear", "Constant velocity in a fixed direction. Bounces off walls when it hits them. Most predictable — the model finds these easiest."],
      ["Sinusoidal", "Primary velocity plus a sinusoidal lateral wobble. The obstacle weaves side-to-side as it moves forward. Harder to predict."],
      ["Random Walk", "Velocity is perturbed by random noise each timestep, drifting unpredictably. Hardest to predict — tests model robustness."],
    ], ["Motion Pattern", "Description"], 2200, 7160),
    spacer(),
    h3("Wall Bouncing"),
    p([normal("When an obstacle's position reaches within "), code("radius"), normal(" cells of a wall, its velocity component in that direction is negated (multiplied by -1). This keeps all obstacles within the grid boundaries for the entire episode.")]),
    spacer(),
    h2("Episode Structure"),
    p("One episode is a sequence of 50 timesteps. The simulator resets (randomises obstacle positions and velocities) at the start of each episode."),
    spacer(),
    ...codeBlock([
      "Episode (50 frames):",
      "  Frame 0  → Frame 1  → Frame 2  → ... → Frame 49",
      "",
      "Sliding window extraction (window = 10 = 5 input + 5 target):",
      "  Sample 0:  frames [0..4]  → input,  frames [5..9]  → target",
      "  Sample 1:  frames [1..5]  → input,  frames [6..10] → target",
      "  Sample 2:  frames [2..6]  → input,  frames [7..11] → target",
      "  ...",
      "  Sample 40: frames [40..44] → input, frames [45..49] → target",
      "",
      "  41 samples per episode (50 - 10 + 1 = 41)",
    ]),
    spacer(),
    h2("Dataset Scale"),
    twoColTable([
      ["Training episodes", "5,000"],
      ["Validation episodes", "500"],
      ["Test episodes", "500"],
      ["Samples per episode", "41 (sliding window)"],
      ["Total training samples", "~205,000"],
      ["Input shape per sample", "[5, 1, 64, 64]  (T, C, H, W)"],
      ["Target shape per sample", "[5, 1, 64, 64]"],
      ["Storage format", "HDF5 files (.h5) — efficient binary format"],
    ], ["Property", "Value"], 3500, 5860),
    spacer(),
    h2("Data Augmentation"),
    p("Since obstacle physics are symmetric (the grid looks the same when flipped or rotated), we apply random augmentations during training to artificially increase variety:"),
    bullet([bold("Horizontal flip: "), normal("mirror the grid left-right with 50% probability")]),
    bullet([bold("Vertical flip: "), normal("mirror the grid top-bottom with 50% probability")]),
    bullet([bold("90° rotation: "), normal("rotate by 0°, 90°, 180°, or 270° with equal probability")]),
    spacer(),
    p("Critically, the same transform is applied to both input and target — the temporal relationship between frames is preserved."),
    spacer(),
    h2("Tensor Shape Convention"),
    p("Throughout the codebase we use PyTorch's standard convention:"),
    ...codeBlock([
      "B = Batch size       (how many samples processed in parallel, e.g. 16)",
      "T = Time steps       (5 for both input and target)",
      "C = Channels         (1, because our grid is binary — one channel)",
      "H = Height           (64)",
      "W = Width            (64)",
      "",
      "Full input tensor:  [B, T, C, H, W]  = [16, 5, 1, 64, 64]",
      "Full target tensor: [B, T, C, H, W]  = [16, 5, 1, 64, 64]",
    ]),
    pageBreak()
  ];
}

// ── SECTION 5: Model Architecture ────────────────────────────────────

function section5() {
  return [
    h1("5. The Deep Learning Model — Architecture Deep Dive"),
    p("The core model is the OccupancyPredictor, which uses a stacked ConvLSTM encoder-decoder architecture. Let us build up to it piece by piece."),
    spacer(),
    h2("Why Not a Plain CNN?"),
    p("A plain CNN sees one frame at a time. It has no memory of previous frames, so it cannot track motion. To predict where an obstacle will be, you need to know where it has been — i.e., you need temporal memory."),
    spacer(),
    h2("Why Not a Plain LSTM?"),
    p("A standard LSTM works on 1D vectors. If we flatten a 64×64 grid into a vector, we get 4,096 numbers. The LSTM loses all spatial structure — it no longer knows which pixels are neighbours. A fast-moving obstacle in the top-left corner would have no relationship to nearby pixels in the representation."),
    spacer(),
    infoBox("The Key Idea of ConvLSTM", [
      new Paragraph({ children: [new TextRun({ text: "ConvLSTM combines LSTM (temporal memory) with CNN (spatial structure). Instead of multiplying vectors by weight matrices (as LSTM does), ConvLSTM applies 2D convolutions. This means the model can track spatially localised patterns — like an obstacle — across time.", size: 22, font: "Arial", color: DARKGRAY })] })
    ], LIGHTBLUE, MIDBLUE),
    spacer(),
    h2("Overall Model Structure"),
    p("The OccupancyPredictor has two phases:"),
    spacer(),
    numbered([bold("Encoding phase (reading the past): "), normal("All 5 input frames are fed through 3 stacked ConvLSTM layers one by one. Each layer reads a frame and updates its hidden state. After processing all 5 frames, the final hidden states capture a compressed spatio-temporal summary of obstacle motion.")]),
    spacer(),
    numbered([bold("Decoding phase (predicting the future): "), normal("The model predicts one future frame at a time, autoregressively. Each predicted frame is fed back in as the next input. This continues 5 times to produce 5 future predictions.")]),
    spacer(),
    ...codeBlock([
      "INPUT:  [B, 5, 1, 64, 64]  ← 5 past occupancy grids",
      "",
      "═══════════ ENCODER ════════════",
      "ConvLSTM Layer 1  (hidden_channels = 32)",
      "  t=0: frame₀ → cell updates h₁, c₁",
      "  t=1: frame₁ → cell updates h₁, c₁",
      "  t=2: frame₂ → cell updates h₁, c₁",
      "  t=3: frame₃ → cell updates h₁, c₁",
      "  t=4: frame₄ → cell updates h₁, c₁  ← final state",
      "        ↓  (h₁ fed to next layer)",
      "ConvLSTM Layer 2  (hidden_channels = 64)",
      "  [same — reads h₁ at each step, produces h₂]",
      "        ↓",
      "ConvLSTM Layer 3  (hidden_channels = 64)",
      "  [same — reads h₂ at each step, produces h₃]",
      "",
      "═══════════ DECODER ════════════",
      "Autoregressive loop (5 iterations):",
      "  step 1: last_frame  → ConvLSTM layers → 1×1 Conv → logit₁ → σ → pred₁",
      "  step 2: pred₁       → ConvLSTM layers → 1×1 Conv → logit₂ → σ → pred₂",
      "  step 3: pred₂       → ConvLSTM layers → 1×1 Conv → logit₃ → σ → pred₃",
      "  step 4: pred₃       → ConvLSTM layers → 1×1 Conv → logit₄ → σ → pred₄",
      "  step 5: pred₄       → ConvLSTM layers → 1×1 Conv → logit₅ → σ → pred₅",
      "",
      "OUTPUT: [B, 5, 1, 64, 64]  ← 5 predicted future logits",
    ]),
    spacer(),
    h2("Layer-by-Layer Parameter Summary"),
    twoColTable([
      ["ConvLSTM Layer 1", "Input channels = 1, Hidden channels = 32, Kernel = 3×3, Padding = 1 (same)"],
      ["ConvLSTM Layer 2", "Input channels = 32, Hidden channels = 64, Kernel = 3×3, Padding = 1"],
      ["ConvLSTM Layer 3", "Input channels = 64, Hidden channels = 64, Kernel = 3×3, Padding = 1"],
      ["Dropout2d", "Applied after each ConvLSTM layer output, rate = 0.1 (10%)"],
      ["Output Conv (1×1)", "Input channels = 64, Output channels = 1, Kernel = 1×1"],
    ], ["Layer", "Configuration"], 2800, 6560),
    spacer(),
    p([bold("Spatial dimensions: "), normal("Since we use padding=1 with a 3×3 kernel, the spatial size (64×64) is preserved through every ConvLSTM layer. This is called 'same' padding — output height and width equal input height and width.")]),
    pageBreak()
  ];
}

// ── SECTION 6: ConvLSTM Cell ─────────────────────────────────────────

function section6() {
  return [
    h1("6. The ConvLSTM Cell — Inside the Core Building Block"),
    p("This is the most important section to understand in detail. Your teacher will almost certainly ask about this."),
    spacer(),
    h2("Recap: Standard LSTM Gates"),
    p("An LSTM cell maintains two state vectors: the hidden state h (short-term memory) and the cell state c (long-term memory). It uses four gates to control information flow:"),
    spacer(),
    twoColTable([
      ["Input gate  i", "How much of the new information do we let in?"],
      ["Forget gate f", "How much of the old cell state do we forget?"],
      ["Cell gate   g", "What new candidate information should we store?"],
      ["Output gate o", "What part of the cell state do we expose as the hidden state?"],
    ], ["Gate", "Role"], 2200, 7160),
    spacer(),
    h2("ConvLSTM: Replace Matrix Multiply with Convolution"),
    p("In a standard LSTM, each gate is computed as:"),
    ...codeBlock([
      "Standard LSTM:  gate = σ(W_x · x  +  W_h · h  +  b)",
      "                            ↑               ↑",
      "                     matrix multiply   matrix multiply",
      "                     (loses spatial)   (loses spatial)",
      "",
      "ConvLSTM:       gate = σ(W_x * x  +  W_h * h  +  b)",
      "                            ↑               ↑",
      "                      2D convolution   2D convolution",
      "                      (keeps spatial)  (keeps spatial)",
    ]),
    spacer(),
    p([normal("Here "), code("*"), normal(" means 2D convolution (not multiplication). The weight matrices become convolutional filters that slide across the spatial grid.")]),
    spacer(),
    h2("The Four Gate Equations (Full Detail)"),
    p("All four gates are computed simultaneously by one large convolution with 4× the hidden channels, then split apart:"),
    spacer(),
    ...codeBlock([
      "combined = concat(x, h)  along channel dim    # x: [B,C_in,H,W]  h: [B,C_hid,H,W]",
      "                                               # combined: [B, C_in+C_hid, H, W]",
      "",
      "all_gates = Conv2D(combined)                  # output: [B, 4×C_hid, H, W]",
      "            (one conv does all 4 gates at once — more efficient)",
      "",
      "# Split the output into 4 equal chunks:",
      "i = sigmoid(all_gates[:, 0*C:1*C])    # Input gate",
      "f = sigmoid(all_gates[:, 1*C:2*C])    # Forget gate",
      "g = tanh(   all_gates[:, 2*C:3*C])    # Cell gate (candidate)",
      "o = sigmoid(all_gates[:, 3*C:4*C])    # Output gate",
      "",
      "# Update cell and hidden state:",
      "c_new = f ⊙ c_prev  +  i ⊙ g          # ⊙ = element-wise multiply",
      "h_new = o ⊙ tanh(c_new)",
    ]),
    spacer(),
    h2("Non-Linear Activation Functions Used"),
    p("This is a very common quiz question. Two activation functions are used inside the ConvLSTM:"),
    spacer(),
    infoBox("Sigmoid — σ(x) = 1 / (1 + e^(-x))", [
      new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: "Output range: (0, 1). Used for: input gate, forget gate, output gate.", size: 22, font: "Arial", color: DARKGRAY })] }),
      new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: "Why sigmoid for gates? Because gates need to act like soft switches — values near 0 mean 'block this' and values near 1 mean 'let this through'. Sigmoid maps any input to a value between 0 and 1, making it perfect for gating.", size: 22, font: "Arial", color: DARKGRAY })] }),
    ], LIGHTBLUE, MIDBLUE),
    spacer(),
    infoBox("Tanh — tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))", [
      new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: "Output range: (-1, 1). Used for: cell gate g (candidate values), and final h_new computation.", size: 22, font: "Arial", color: DARKGRAY })] }),
      new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: "Why tanh for values? Because feature values can be positive (obstacle present) or negative (absence of obstacle). Tanh allows both signs, is zero-centred, and keeps gradients healthy during backpropagation.", size: 22, font: "Arial", color: DARKGRAY })] }),
    ], GREENBG, GREEN),
    spacer(),
    h2("Weight Initialisation Tricks"),
    p("Good initialisation helps the model train faster and more stably. We use two techniques:"),
    bullet([bold("Orthogonal initialisation for conv weights: "), normal("ensures that at the start of training, information flows without being amplified or squashed. Prevents vanishing/exploding gradients early on.")]),
    bullet([bold("Forget gate bias = 1.0: "), normal("by initialising the forget gate bias to 1, all forget gates start near σ(1) ≈ 0.73. This means the model starts by remembering most of its cell state, which prevents the cell state from collapsing to zero in the first few steps. This is a standard LSTM best practice.")]),
    spacer(),
    h2("Spatial Dimensions Through the Cell"),
    p("When a 64×64 feature map goes through the ConvLSTM cell, what comes out?"),
    ...codeBlock([
      "Input x:      [B,  1, 64, 64]   (for layer 1)",
      "Hidden h:     [B, 32, 64, 64]   (layer 1 hidden state)",
      "Combined:     [B, 33, 64, 64]   (x and h concatenated on channel axis)",
      "Conv output:  [B, 128, 64, 64]  (4 × 32 = 128 channels; padding keeps 64×64)",
      "After split:  each gate is [B, 32, 64, 64]",
      "c_new:        [B, 32, 64, 64]",
      "h_new:        [B, 32, 64, 64]",
    ]),
    spacer(),
    p("Every single cell in the 64×64 grid has its own independent LSTM dynamics — 4,096 parallel LSTMs, but sharing weights (that is what the convolution achieves)."),
    spacer(),
    h2("Dropout2d"),
    p([bold("What it does: "), normal("During training, randomly zeroes out entire channel feature maps with probability p=0.1. Unlike standard Dropout which zeroes individual elements, Dropout2d zeroes whole spatial channels. This is more effective for convolutional features because adjacent pixels are highly correlated.")]),
    spacer(),
    p([bold("Why we use it: "), normal("Reduces overfitting and enables Monte Carlo Dropout uncertainty estimation during inference (see Section 9).")]),
    spacer(),
    p([bold("During training: "), normal("dropout is ON (stochastic). During evaluation/inference: dropout is normally OFF (deterministic), but we deliberately turn it ON for uncertainty estimation.")]),
    pageBreak()
  ];
}

// ── SECTION 7: Training ───────────────────────────────────────────────

function section7() {
  return [
    h1("7. Training — What the Model Learns and How"),
    h2("What Does 'Training' Actually Mean Here?"),
    p("Training adjusts the convolutional filter weights inside every ConvLSTM gate so that the model becomes better at predicting future occupancy grids. We show the model hundreds of thousands of examples, compare its predictions to the ground truth, compute an error (loss), and nudge the weights slightly in the direction that reduces that error."),
    spacer(),
    p("This process is called gradient descent with backpropagation through time (BPTT)."),
    spacer(),
    h2("Optimiser: AdamW"),
    p("We use AdamW to update the weights. AdamW is an improvement over standard Adam:"),
    bullet([bold("Momentum: "), normal("accumulates a moving average of past gradients to smooth updates")]),
    bullet([bold("Adaptive learning rate: "), normal("each weight gets its own learning rate based on how much it has been updated")]),
    bullet([bold("Weight decay (L2 regularisation): "), normal("penalises large weights, preventing overfitting. Set to 1e-5 in our config.")]),
    spacer(),
    twoColTable([
      ["Learning rate", "3 × 10⁻⁴  (0.0003)"],
      ["Weight decay", "1 × 10⁻⁵  (0.00001)"],
      ["Gradient clipping", "Max gradient norm = 1.0 (prevents exploding gradients)"],
      ["Batch size", "16 (16 samples per weight update)"],
      ["Epochs", "50 maximum"],
      ["Early stopping patience", "10 epochs (stop if val loss does not improve)"],
    ], ["Hyperparameter", "Value"], 3000, 6360),
    spacer(),
    h2("Learning Rate Scheduler: Cosine Annealing"),
    p("The learning rate is not fixed — it follows a cosine schedule. It starts at 3×10⁻⁴, gradually decreases following a cosine curve, and reaches near zero at epoch 50. This helps the model converge finely toward the end of training when it is already close to a good solution."),
    spacer(),
    ...codeBlock([
      "Epoch 1:   lr = 3e-4  (full learning rate)",
      "Epoch 10:  lr ≈ 2.8e-4",
      "Epoch 25:  lr ≈ 1.5e-4  (halfway down)",
      "Epoch 50:  lr ≈ 0       (nearly stopped)",
    ]),
    spacer(),
    h2("Gradient Clipping"),
    p([normal("Before each weight update, we check the magnitude of the gradient vector. If it exceeds 1.0, we scale it down so its norm equals exactly 1.0. This prevents "), bold("exploding gradients"), normal(" — a common problem in recurrent networks where gradients can grow exponentially as they propagate back through time steps.")]),
    spacer(),
    h2("Checkpointing"),
    p("After every epoch, we evaluate the model on the validation set. If the validation loss is lower than any previous epoch, we save the model weights as best_model.pt. This ensures we always keep the best version of the model even if training overshoots."),
    pageBreak()
  ];
}

// ── SECTION 8: Loss Function ──────────────────────────────────────────

function section8() {
  return [
    h1("8. The Loss Function — How We Measure Error"),
    p("We use a weighted combination of three loss functions. Each one catches a different type of error."),
    spacer(),
    infoBox("Total Loss Formula", [
      new Paragraph({ children: [new TextRun({ text: "L_total = 1.0 × L_BCE  +  0.5 × L_Focal  +  0.2 × L_SSIM", size: 24, bold: true, font: "Courier New", color: "1a1a2e" })] })
    ], LIGHTBLUE, MIDBLUE),
    spacer(),
    h2("1. Binary Cross-Entropy (BCE) Loss — weight 1.0"),
    p("BCE is the standard loss for binary classification. Each cell in the grid is independently classified as occupied or free."),
    spacer(),
    ...codeBlock([
      "For one cell:  L = -(y × log(p) + (1-y) × log(1-p))",
      "  y = ground truth (0 or 1)",
      "  p = predicted probability (output of sigmoid, between 0 and 1)",
      "",
      "If y=1 and p=0.9 (confident and correct):  L = -log(0.9) ≈ 0.105  (low loss)",
      "If y=1 and p=0.1 (confident and wrong):    L = -log(0.1) ≈ 2.303  (high loss)",
    ]),
    spacer(),
    p([bold("Why we need it: "), normal("BCE is the bedrock — it directly measures pixel-level prediction accuracy.")]),
    spacer(),
    h2("2. Focal Loss — weight 0.5"),
    p("Our grids are sparse — most cells are free (value 0) and only a few are occupied. BCE treats all cells equally. The model can get away with predicting 'all zeros' and still achieve low BCE loss because it would be correct for ~95% of cells. This is the class imbalance problem."),
    spacer(),
    ...codeBlock([
      "Focal Loss: L = -α × (1 - p_t)^γ × log(p_t)",
      "  α = 0.25  (down-weights the majority class — free cells)",
      "  γ = 2.0   (focusing parameter)",
      "  p_t = predicted probability of the correct class",
      "",
      "When the model is confident and correct:  (1-p_t)^γ ≈ 0  → loss ≈ 0  (easy example ignored)",
      "When the model is uncertain or wrong:     (1-p_t)^γ ≈ 1  → loss = full  (hard example emphasised)",
    ]),
    spacer(),
    p([bold("Why we need it: "), normal("Focal loss forces the model to focus on the hard examples — the occupied cells it gets wrong — rather than easily predicting empty space.")]),
    spacer(),
    h2("3. SSIM Loss — weight 0.2"),
    p("Structural Similarity Index (SSIM) measures how visually similar two images are — not just pixel-by-pixel, but in terms of local patterns, contrast, and structure. A prediction can have low BCE loss but still look wrong spatially (shifted obstacle, wrong shape)."),
    spacer(),
    ...codeBlock([
      "SSIM computes, for each local window:",
      "  - Mean luminance (μ₁, μ₂)",
      "  - Variance (σ₁², σ₂²)",
      "  - Cross-covariance (σ₁₂)",
      "",
      "  SSIM = [(2μ₁μ₂ + C₁)(2σ₁₂ + C₂)] / [(μ₁² + μ₂² + C₁)(σ₁² + σ₂² + C₂)]",
      "",
      "  SSIM = 1.0 means perfect structural match",
      "  SSIM = 0.0 means completely dissimilar",
      "",
      "  SSIM Loss = 1 - SSIM  (so 0 is perfect, higher is worse)",
    ]),
    spacer(),
    p([bold("Why we need it: "), normal("SSIM catches structural errors that BCE misses. If the model predicts an obstacle 2 cells to the left of where it actually is, BCE penalises each wrong pixel equally. SSIM penalises the spatial shift more holistically.")]),
    spacer(),
    h2("The Output Logit vs Probability Distinction"),
    p("This is an important implementation detail. The model's final 1×1 convolution outputs raw values called logits — these can be any real number, not constrained to [0,1]. To get probabilities, we apply sigmoid:"),
    ...codeBlock([
      "logit   = model output  ∈ (-∞, +∞)",
      "prob    = sigmoid(logit) ∈ (0, 1)",
      "",
      "BCE loss uses logits directly (numerically more stable via log-sum-exp trick)",
      "SSIM loss uses probabilities (needs values in [0,1])",
      "Planning uses probabilities (interpret as occupancy likelihood)",
    ]),
    pageBreak()
  ];
}

// ── SECTION 9: Planning ───────────────────────────────────────────────

function section9() {
  return [
    h1("9. Planning on Top of Predictions"),
    h2("CostMapHead — Fusing 5 Predictions into One Map"),
    p("After prediction, we have 5 future occupancy maps. The A* planner needs a single cost map. The CostMapHead is a small CNN that fuses all 5 predicted frames:"),
    spacer(),
    ...codeBlock([
      "Input:  [B, 5, 1, H, W]  → squeeze channel → [B, 5, H, W]",
      "  Conv2d(5  → 16 channels, kernel 3×3) + ReLU",
      "  Conv2d(16 → 16 channels, kernel 3×3) + ReLU",
      "  Conv2d(16 →  1 channel,  kernel 1×1) + Sigmoid",
      "Output: [B, 1, H, W]  — cost value in [0,1] for every cell",
    ]),
    spacer(),
    p("The ReLU (Rectified Linear Unit) activation used here: ReLU(x) = max(0, x). It zeroes out negative values and passes positive values unchanged. It is the standard activation for intermediate CNN layers because it is fast, sparse, and avoids the vanishing gradient problem."),
    spacer(),
    h2("Uncertainty Filter — MC Dropout"),
    p("The model's dropout layers are kept active during inference. We run 10 forward passes through the same input. Because dropout randomly disables neurons each time, we get 10 slightly different predictions:"),
    ...codeBlock([
      "Pass 1:  predicted grids (with dropout pattern A)",
      "Pass 2:  predicted grids (with dropout pattern B)",
      "...",
      "Pass 10: predicted grids (with dropout pattern J)",
      "",
      "Mean:     average across 10 passes  → best estimate",
      "Variance: spread across 10 passes  → uncertainty map",
      "",
      "High variance = model is unsure about this region",
      "Low variance  = model is confident",
      "",
      "Inflated cost = mean_cost + 0.5 × (variance / max_variance)",
    ]),
    spacer(),
    p("This makes the planner conservative — it avoids regions where the prediction is uncertain, even if the mean prediction says they are probably safe."),
    spacer(),
    h2("A* Planner"),
    p("A* is a classical graph search algorithm. It finds the path from start to goal with the minimum total cost."),
    ...codeBlock([
      "f(n) = g(n) + h(n)",
      "  g(n) = actual cost from start to node n",
      "  h(n) = heuristic estimate from n to goal",
      "         (we use Euclidean distance: √(Δrow² + Δcol²))",
      "",
      "Connectivity: 8-directional (can move diagonally)",
      "Diagonal move cost: √2 ≈ 1.414 (slightly more expensive than cardinal)",
      "Edge cost: move_cost × (1 + cell_cost_value)",
    ]),
    spacer(),
    h2("Path Smoother"),
    p("A* returns a list of discrete grid cells, which gives a jagged path with hard 45° turns. We fit a cubic spline through the waypoints to produce a smooth continuous trajectory:"),
    bullet("Parameterise the path by arc length (cumulative Euclidean distance between waypoints)"),
    bullet("Fit a cubic spline for row and column coordinates separately"),
    bullet("Resample at 5× the original density for a smooth output"),
    pageBreak()
  ];
}

// ── SECTION 10: Evaluation ────────────────────────────────────────────

function section10() {
  return [
    h1("10. Evaluation — How We Know It Works"),
    h2("Prediction Quality Metrics"),
    twoColTable([
      ["IoU (Intersection over Union)", "Area of overlap between predicted and actual occupied cells, divided by their union. 1.0 = perfect match. 0.0 = no overlap at all."],
      ["F1 Score", "Harmonic mean of precision and recall. Precision = of cells we predicted as occupied, how many actually were? Recall = of actually occupied cells, how many did we catch?"],
    ], ["Metric", "Meaning"], 2800, 6560),
    spacer(),
    p([normal("Both are computed "), bold("per timestep"), normal(" (IoU_t1 through IoU_t5) and averaged. We expect IoU to decrease as we predict further into the future — predicting 1 step ahead is easier than 5 steps ahead.")]),
    spacer(),
    h2("Path Quality Metrics"),
    twoColTable([
      ["Success Rate", "Fraction of test episodes where the agent reached the goal within 3 cells, without colliding with any obstacle in the actual (not predicted) future grids. This is the most important metric."],
      ["Path Length", "Total Euclidean distance of the planned path. Shorter is generally better, but not at the expense of safety."],
      ["ADE (Average Displacement Error)", "Average distance between each point on the planned path and the corresponding point on the oracle (optimal) path. Measures how closely we match ideal behaviour."],
      ["FDE (Final Displacement Error)", "Distance between the endpoint of our path and the endpoint of the oracle path. Measures whether we ended up in the right place."],
    ], ["Metric", "Meaning"], 2800, 6560),
    pageBreak()
  ];
}

// ── SECTION 11: Full Pipeline ─────────────────────────────────────────

function section11() {
  return [
    h1("11. The Full Pipeline — Everything Together"),
    p("Here is every single step from raw environment to planned path, with data shapes at each stage:"),
    spacer(),
    ...codeBlock([
      "1. SIMULATOR",
      "   GridEnvironment.rollout(50) → list of 50 binary grids, each [64, 64]",
      "",
      "2. DATASET",
      "   Sliding window → input [5, 64, 64], target [5, 64, 64]",
      "   Saved to HDF5. Loaded as tensors: input [B,5,1,64,64], target [B,5,1,64,64]",
      "",
      "3. ENCODER (OccupancyPredictor — encoding phase)",
      "   For each of 5 input frames:",
      "     ConvLSTM Layer 1: [B,1,64,64] → h₁ [B,32,64,64], c₁ [B,32,64,64]",
      "     ConvLSTM Layer 2: h₁          → h₂ [B,64,64,64], c₂ [B,64,64,64]",
      "     ConvLSTM Layer 3: h₂          → h₃ [B,64,64,64], c₃ [B,64,64,64]",
      "   Final states (h₁,c₁), (h₂,c₂), (h₃,c₃) carry temporal summary",
      "",
      "4. DECODER (OccupancyPredictor — decoding phase, 5 steps)",
      "   Each step: input [B,1,64,64] → 3× ConvLSTM → 1×1 Conv → logit [B,1,64,64]",
      "   sigmoid(logit) → prob [B,1,64,64]  used as next input",
      "   Stack 5 outputs → [B,5,1,64,64]",
      "",
      "5. COST MAP HEAD",
      "   [B,5,1,64,64] → squeeze → [B,5,64,64]",
      "   CNN (3 layers) → [B,1,64,64]   cost values in [0,1]",
      "",
      "6. UNCERTAINTY FILTER (10 MC Dropout passes)",
      "   mean cost [64,64] + 0.5 × normalised variance [64,64]",
      "   → inflated cost map [64,64]",
      "",
      "7. A* PLANNER",
      "   cost_map [64,64], start=(r,c), goal=(60,60)",
      "   → raw waypoints: list of (row, col) cells",
      "",
      "8. PATH SMOOTHER",
      "   Cubic spline through waypoints → smooth_path [N, 2]",
    ]),
    pageBreak()
  ];
}

// ── SECTION 12: Quick Reference ───────────────────────────────────────

function section12() {
  return [
    h1("12. Key Numbers and Facts — Quick Reference for Quiz"),
    spacer(),
    infoBox("If Your Teacher Asks Only One Thing About the Architecture", [
      new Paragraph({ children: [new TextRun({ text: "The model is a 3-layer stacked ConvLSTM encoder-decoder. Each ConvLSTM layer has 4 convolutional gates (input, forget, cell, output) that use 3×3 convolutions instead of matrix multiplications. The encoder reads 5 past occupancy grids and builds a spatio-temporal hidden state. The decoder autoregressively generates 5 future occupancy grids one at a time, feeding each prediction back as the next input.", size: 22, font: "Arial", color: DARKGRAY })] })
    ], LIGHTBLUE, MIDBLUE),
    spacer(),
    h2("Numbers to Know"),
    twoColTable([
      ["Grid size", "64 × 64 cells"],
      ["Input frames (T_in)", "5 past frames"],
      ["Output frames (T_out)", "5 predicted future frames"],
      ["ConvLSTM layers", "3"],
      ["Hidden channels (per layer)", "32, 64, 64"],
      ["Kernel size (all convolutions)", "3×3"],
      ["Padding", "1 (same — preserves spatial size)"],
      ["Dropout rate", "0.1 (10%)"],
      ["MC Dropout samples", "10 forward passes"],
      ["Output activation", "Sigmoid (produces probability in [0,1])"],
      ["Gate activations", "Sigmoid for i, f, o gates; Tanh for g gate and final h"],
      ["Loss function", "BCE (×1.0) + Focal (×0.5) + SSIM (×0.2)"],
      ["Optimiser", "AdamW"],
      ["Learning rate", "3 × 10⁻⁴ with cosine annealing"],
      ["Batch size", "16"],
      ["Planner", "A* with Euclidean heuristic, 8-directional"],
      ["Smoother", "Cubic spline (arc-length parameterised)"],
      ["Training samples", "~205,000"],
      ["Evaluation: prediction", "IoU and F1 per timestep"],
      ["Evaluation: planning", "Success rate, ADE, FDE, path length"],
    ], ["Fact", "Value"], 3500, 5860),
    spacer(),
    h2("Likely Quiz Questions and Answers"),
    spacer(),
    twoColTable([
      ["What non-linear functions did you use?", "Sigmoid (gates, output) and Tanh (cell gate, hidden state update). ReLU in the CostMapHead CNN."],
      ["How many layers does your model have?", "3 ConvLSTM layers in the encoder-decoder, plus a 3-layer CNN in the CostMapHead."],
      ["Why ConvLSTM over plain CNN?", "CNN has no temporal memory. ConvLSTM combines spatial convolution with LSTM recurrence to track obstacle motion across time."],
      ["Why ConvLSTM over plain LSTM?", "Plain LSTM destroys spatial structure by flattening the grid to a vector. ConvLSTM keeps the 2D structure intact."],
      ["What is the forget gate bias initialised to?", "1.0, so the model starts by remembering most of its cell state — prevents early collapse."],
      ["What is MC Dropout?", "Running inference with dropout ON multiple times to get a distribution of predictions; the variance measures uncertainty."],
      ["Why three loss functions?", "BCE for pixel accuracy, Focal for class imbalance (sparse grids), SSIM for spatial/structural quality."],
      ["What does autoregressive decoding mean?", "Each predicted frame is fed back in as the input for the next prediction step, rather than using a fixed input."],
      ["What is padding=1 with a 3×3 kernel called?", "Same padding — the output spatial size equals the input spatial size (64×64 throughout)."],
      ["What does Dropout2d do differently from Dropout?", "It zeroes entire feature map channels instead of individual elements, which is better suited for spatially correlated CNN features."],
    ], ["Question", "Answer"], 3500, 5860),
  ];
}

// ── BUILD DOCUMENT ────────────────────────────────────────────────────

const doc = new Document({
  numbering: {
    config: [
      { reference: "bullets",
        levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } },
        { level: 1, format: LevelFormat.BULLET, text: "◦", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 1080, hanging: 360 } } } }] },
      { reference: "numbers",
        levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
          style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    ]
  },
  styles: {
    default: { document: { run: { font: "Arial", size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 36, bold: true, font: "Arial", color: BLUE },
        paragraph: { spacing: { before: 400, after: 200 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Arial", color: MIDBLUE },
        paragraph: { spacing: { before: 300, after: 160 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: "Arial", color: ACCENT },
        paragraph: { spacing: { before: 240, after: 120 }, outlineLevel: 2 } },
    ]
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 }
      }
    },
    children: [
      ...coverPage(),
      ...tocPage(),
      ...section1(),
      ...section2(),
      ...section3(),
      ...section4(),
      ...section5(),
      ...section6(),
      ...section7(),
      ...section8(),
      ...section9(),
      ...section10(),
      ...section11(),
      ...section12(),
    ]
  }]
});

Packer.toBuffer(doc).then(buf => {
  fs.writeFileSync('/home/claude/project_explainer.docx', buf);
  console.log('Done');
});