export const site = {
  title: "A Compact Wide & Deep ECG Classifier",
  short: "ECG · WideDeep",
  description:
    "A 345,709-parameter wide and deep NN–LSTM–Transformer that classifies 12-lead ECGs into 27 cardiac findings and beats the 13.6M-parameter PhysioNet 2020 reference.",
  repo: "https://github.com/Siddu-bure/A-compact-Wide-Deep-Learning-ECG-classification",
  release:
    "https://github.com/Siddu-bure/A-compact-Wide-Deep-Learning-ECG-classification/releases/tag/dataset-v1",
  dataset:
    "https://github.com/Siddu-bure/A-compact-Wide-Deep-Learning-ECG-classification/releases/download/dataset-v1/ecg-btp-dataset-v1.zip",
  datasetSha:
    "19eafcd5c26b95ac833105c0bb91c36eba73a836f86fd876426258b16e6ced92",
  physionet: "https://physionet.org/content/challenge-2020/1.0.2/",
  paper: "/docs/paper.pdf",
  slides: "/docs/slides.pdf",
  authors: [
    { name: "Siddardha Bure", role: "School of AI & Data Science" },
    { name: "Akshay Sake", role: "Computer Science & Engineering" },
    { name: "Debasis Das", role: "Computer Science & Engineering" },
  ],
  institution: "Indian Institute of Technology Jodhpur",
  vercel:
    "https://vercel.com/new/git-import?project=https://github.com/Siddu-bure/A-compact-Wide-Deep-Learning-ECG-classification",
};

export const numbers = {
  params: "345,709",
  paramsFull: "11,134,829",
  referenceParams: "13.6M",
  classes: 27,
  patients: "43,217",
  testPatients: "12,933",
  hospitals: 6,
  score: "0.5774",
  scoreReference: "0.533",
  delta: "+0.044",
};
