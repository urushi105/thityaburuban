// ============================================================
// learner.js ： 再検知ジェスチャーを「その場で学習」するファイル
//               （Teachable Machine のような仕組み）
//
// 流れ
//   1. 画像（フレーム）を 224x224 に縮めて、特徴抽出モデル(embed.onnx)に入れる
//        → 1280個の数字（特徴）が出てくる。似た画像は、似た数字になる
//   2. 学習：ジェスチャーの画像の特徴と、手を下ろした画像の特徴を覚える
//   3. 判定：新しい画像の特徴が、どちらに近いかを調べる
//
// ※ 特徴どうしの近さは「コサイン類似度」（-1〜1。1に近いほど似ている）で測ります
// ※ このファイルは「画面」や「音声」には関係しません
// ============================================================

import { LEARN } from "./config.js";


const ort = window.ort;

const EMBED_SIZE = 224;       // ※ 特徴抽出モデルに入れる画像の大きさ

let session = null;           // ※ 特徴抽出モデルの推論を行うもの
let workCanvas = null;        // ※ 画像を縮めるための作業用の画像
let workContext = null;

const samples = { gesture: [], background: [] };    // ※ 覚えた特徴（ラベルごと）
let trained = false;



// ------------------------------------------------------------
// 特徴抽出モデルを読み込む
//   ※ detector.js の loadModel() のあとに呼びます（ONNX Runtime の準備が済んでいるため）
// ------------------------------------------------------------
export async function loadEmbedder() {

  const response = await fetch(LEARN.EMBED_PATH);

  if (!response.ok) {
    throw new Error(`特徴抽出モデルが見つかりません（${LEARN.EMBED_PATH}）。model フォルダに embed.onnx を置いてください。`);
  }

  const buffer = await response.arrayBuffer();

  session = await ort.InferenceSession.create(new Uint8Array(buffer), {
    executionProviders: ["wasm"],
  });

  workCanvas = document.createElement("canvas");
  workCanvas.width = EMBED_SIZE;
  workCanvas.height = EMBED_SIZE;
  workContext = workCanvas.getContext("2d", { willReadFrequently: true });
}


// ------------------------------------------------------------
// 画像（カメラ映像の今の1コマ）から、特徴（長さ1の数字の並び）を取り出す
// ------------------------------------------------------------
export async function embedFrame(video) {

  // ※ カメラ映像の全体を、正方形に縮めて描く
  workContext.drawImage(video, 0, 0, video.videoWidth, video.videoHeight, 0, 0, EMBED_SIZE, EMBED_SIZE);

  const pixels = workContext.getImageData(0, 0, EMBED_SIZE, EMBED_SIZE).data;

  // ※ モデルが欲しい並び（R全部 → G全部 → B全部、0〜1の小数）に直す
  const area = EMBED_SIZE * EMBED_SIZE;
  const input = new Float32Array(3 * area);

  for (let i = 0; i < area; i++) {
    input[i]            = pixels[i * 4]     / 255;
    input[area + i]     = pixels[i * 4 + 1] / 255;
    input[2 * area + i] = pixels[i * 4 + 2] / 255;
  }

  const tensor = new ort.Tensor("float32", input, [1, 3, EMBED_SIZE, EMBED_SIZE]);
  const outputs = await session.run({ [session.inputNames[0]]: tensor });
  const raw = outputs[session.outputNames[0]].data;

  // ※ 長さを1にそろえる（こうすると、内積がそのままコサイン類似度になる）
  let norm = 0;
  for (let i = 0; i < raw.length; i++) norm += raw[i] * raw[i];
  norm = Math.sqrt(norm) || 1;

  const vector = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i++) vector[i] = raw[i] / norm;

  return vector;
}


// ------------------------------------------------------------
// 2つの特徴の近さ（コサイン類似度）。長さ1にそろえてあるので内積でよい
// ------------------------------------------------------------
function similarity(a, b) {

  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];

  return sum;
}


// ------------------------------------------------------------
// 覚えた特徴のうち、似ている上位 TOP_K 枚の平均の近さ
// ------------------------------------------------------------
function topKSimilarity(vector, list, skipIndex = -1) {

  const values = [];

  for (let i = 0; i < list.length; i++) {
    if (i === skipIndex) continue;
    values.push(similarity(vector, list[i]));
  }

  if (values.length === 0) return 0;

  values.sort((x, y) => y - x);

  const k = Math.min(LEARN.TOP_K, values.length);
  let sum = 0;
  for (let i = 0; i < k; i++) sum += values[i];

  return sum / k;
}



// ------------------------------------------------------------
// 学習用の画像（特徴）を1枚加える
//   label : "gesture"（再検知ジェスチャー）または "background"（手を下ろした状態）
// ------------------------------------------------------------
export function addSample(label, vector) {
  samples[label].push(vector);
}


// ------------------------------------------------------------
// 覚えた画像をすべて消す（学習をやり直すとき）
// ------------------------------------------------------------
export function resetSamples() {
  samples.gesture = [];
  samples.background = [];
  trained = false;
}


// ※ 判定の「点数」＝ ジェスチャーとの近さ － 手を下ろした状態との近さ
let threshold = 0;     // ※ この点数を超えたらジェスチャーと判定（学習で自動的に決まる）


// ------------------------------------------------------------
// 学習する
//   ※ 「学習」といっても、特徴を覚えて、判定のしきい値を決めるだけです（計算は一瞬）
//   戻り値: { ok, gestureCount, backgroundCount, selfCheck, positive, negative, threshold }
//     selfCheck : 覚えた画像を1枚ずつ除いて判定してみたときの正解率（0〜1）
//     positive  : ジェスチャーの画像の点数の平均 ／ negative : 手を下ろした画像の点数の平均
// ------------------------------------------------------------
export function train() {

  const gestureCount = samples.gesture.length;
  const backgroundCount = samples.background.length;

  const failed = { ok: false, gestureCount, backgroundCount, selfCheck: 0, positive: 0, negative: 0, threshold: 0 };

  // ※ どちらかが少なすぎると、判定できない
  if (gestureCount < 3 || backgroundCount < 3) {
    trained = false;
    return failed;
  }

  // --- 覚えた画像を1枚ずつ除いて、点数を出してみる ---
  const positiveScores = [];
  const negativeScores = [];

  for (let i = 0; i < gestureCount; i++) {
    const g = topKSimilarity(samples.gesture[i], samples.gesture, i);
    const b = topKSimilarity(samples.gesture[i], samples.background);
    positiveScores.push(g - b);
  }

  for (let i = 0; i < backgroundCount; i++) {
    const g = topKSimilarity(samples.background[i], samples.gesture);
    const b = topKSimilarity(samples.background[i], samples.background, i);
    negativeScores.push(g - b);
  }

  const mean = (list) => list.reduce((sum, v) => sum + v, 0) / list.length;

  const positive = mean(positiveScores);
  const negative = mean(negativeScores);

  // ※ ジェスチャーと手を下ろした状態の点数がほとんど違わない → 見分けられない
  if (positive - negative < 0.005) {
    trained = false;
    return { ...failed, positive, negative };
  }

  // --- しきい値：2つの平均の間（THRESHOLD_RATIO の位置） ---
  threshold = negative + LEARN.THRESHOLD_RATIO * (positive - negative);

  const correct =
    positiveScores.filter((v) => v > threshold).length +
    negativeScores.filter((v) => v <= threshold).length;

  trained = true;

  return {
    ok: true,
    gestureCount,
    backgroundCount,
    selfCheck: correct / (gestureCount + backgroundCount),
    positive,
    negative,
    threshold,
  };
}


// ------------------------------------------------------------
// 学習が済んでいるか
// ------------------------------------------------------------
export function isTrained() {
  return trained;
}


// ------------------------------------------------------------
// 判定する
//   戻り値: { match, score, threshold }
//     match : 学習したジェスチャーだと判定したら true
//     score : 点数（ジェスチャーとの近さ － 手を下ろした状態との近さ）
// ------------------------------------------------------------
export function predict(vector) {

  const score = topKSimilarity(vector, samples.gesture) - topKSimilarity(vector, samples.background);

  return { match: score > threshold, score, threshold };
}
