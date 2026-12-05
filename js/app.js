// ============================================================
// app.js ： アプリ全体をまとめるファイル（司令塔）
//
// このファイルがやること
//   ・画面（ホーム／詳細設定）の操作
//   ・カメラ・モデル・音声の準備
//   ・検出を繰り返し行い、結果を各部品に渡す
//   ・アプリの状態を管理する
//
// アプリの状態（state）
//   loading  : 準備中（カメラとモデルを読み込んでいる）
//   learning : 再検知ジェスチャーの学習中（「○秒後に学習」→ 撮影 → 学習）
//   scanning : 食卓スキャン中（初期案内・再検知の直後に、食卓を調べている）
//   guiding  : 案内中（案内のあと。再検知ジェスチャーを待っている）
//   error    : カメラやモデルに問題があって動けない
//
//   処理の流れ
//     3.1 検証開始     : 起動 →「○秒後に学習を開始」→ ジェスチャーを撮影 → フレーム分割 → 学習
//     3.2 初期案内     : 熱い物の方向 → ほかの物の方向（お盆の中心から見た時計の方向）
//     3.3 食事動作     : 食べ物を探して食べる。動かした・忘れたときは「再検知」ジェスチャー
//                        → もう一度スキャンして案内（食事が終わるまで何回でも）
//     3.4 検証終了     : 食事が終わったら再検知 → 食べ物が見つからない →「食事が終わりました」
//
//   loading → learning → scanning → guiding → scanning → guiding → ...
//                                      ↑__再検知__↓
// ============================================================

import { MODEL, GESTURE, ACTION_LABELS, SCAN, SPEECH, UI, LEARN } from "./config.js";
import { loadModel, detect } from "./detector.js";
import { startCamera, restartCamera, setZoom, isReady } from "./camera.js";
import { createGestureEngine } from "./gesture.js";
import { createScanner, buildInitialMessages, buildRedetectMessages, clockHour } from "./guide.js";
import { loadEmbedder, embedFrame, addSample, train, isTrained, predict, resetSamples } from "./learner.js";
import { describeClass } from "./classes.js";
import { initSpeech, say, announceUI, isBusy } from "./speech.js";
import { settings, loadSettings, saveSettings, clampStep } from "./settings.js";
import { log, saveLogFile } from "./logger.js";
import { drawDetections } from "./overlay.js";



// ============================================================
// 1. 画面の部品を取得する
// ============================================================
const $ = (id) => document.getElementById(id);

const homeScreen    = $("home");
const settingsSheet = $("settings");
const videoElement  = $("camera");
const overlayCanvas = $("overlay");
const transcript    = $("transcript");
const liveRegion    = $("liveRegion");

const openSettingsButton  = $("openSettings");
const closeSettingsButton = $("closeSettings");

const modelNameText = $("modelName");
const rateValueText = $("rateValue");
const zoomValueText = $("zoomValue");
const rateNote      = $("rateNote");
const zoomNote      = $("zoomNote");
const saveStatus    = $("saveStatus");



// ============================================================
// 2. アプリの状態
// ============================================================
let state = "loading";
let modelReady = false;
let trayExpected = false;   // ※ モデルに「お盆」のクラスがあるか（あれば、お盆の中心を基準にする）

let scanner = null;          // ※ 食卓スキャンの集計係
let scanKind = "initial";    // ※ スキャンの種類："initial"（初期案内）または "redetect"（再検知）
let scanOpenAt = 0;          // ※ この時刻からスキャンの撮影を始める
let scanCloseAt = 0;         // ※ この時刻でスキャンを終える



// ------------------------------------------------------------
// 状態を変える
// ------------------------------------------------------------
function setState(next) {

  log("state", `${state} -> ${next}`);
  state = next;
}



// ============================================================
// 3. 文字起こし（ホーム画面の黒い部分）
// ============================================================

// ------------------------------------------------------------
// 読み上げる文章を、文字起こしに1行追加する（新しいものが上）
// ------------------------------------------------------------
function addTranscriptLine(text) {

  const line = document.createElement("div");
  line.className = "line";
  line.textContent = text;

  transcript.prepend(line);

  // ※ 決めた行数を超えた古い行は消す
  while (transcript.children.length > UI.TRANSCRIPT_LINES) {
    transcript.lastChild.remove();
  }
}



// ============================================================
// 4. 初期案内・再検知
// ============================================================

// ------------------------------------------------------------
// 食卓スキャンを始める（初期案内・再検知の両方で使う）
//   kind : "initial"（初期案内）または "redetect"（再検知）
// ------------------------------------------------------------
function beginScan(kind) {

  scanKind = kind;
  setState("scanning");

  scanner = createScanner();

  const now = performance.now();
  scanOpenAt = now + SCAN.WAIT_MS;                      // ※ 手を下ろす時間を待ってから撮影
  scanCloseAt = scanOpenAt + SCAN.DURATION_MS;
}


// ------------------------------------------------------------
// 初期案内を始める（学習が終わったあと、1回だけ）
// ------------------------------------------------------------
function startGuidance() {

  gestureEngine.reset();

  say("案内を始めます。手を下ろして、そのままお待ちください。", { interrupt: true });

  beginScan("initial");
}


// ------------------------------------------------------------
// 再検知する（もう一度、食卓をスキャンして案内する）
//   ※ 食事が終わるまで何回でも使えます。食べ物が無ければ「食事が終わりました」と案内されます
// ------------------------------------------------------------
function redetect() {

  if (state !== "guiding") {
    return false;
  }

  gestureEngine.reset();

  say("再検知します。手を下ろして、そのままお待ちください。", { interrupt: true });

  beginScan("redetect");

  return true;
}


// ------------------------------------------------------------
// スキャンが終わったとき：結果をまとめて、案内を読み上げる
// ------------------------------------------------------------
function finishScan(frameWidth, frameHeight) {

  const result = scanner.finish(frameWidth, frameHeight, { trayExpected: trayExpected });
  const messages = (scanKind === "redetect")
    ? buildRedetectMessages(result)
    : buildInitialMessages(result);

  // ※ 食事が終わったと案内したときは、ログに残す（学習・再検知は引き続き使えます）
  if (messages.length === 1 && messages[0] === "食事が終わりました。") {
    log("state", "食事終了（食べ物が見つかりません）");
  }

  scanner = null;

  // ※ 評価用：基準点の座標と、各物の位置（x,y）・時計の方向・角度も残す
  const ref = result.reference;
  const summary = result.items
    .map((i) => `${i.ja}=${i.center ? "中央" : i.hour + "時"}(x=${Math.round(i.x)},y=${Math.round(i.y)},角度=${Math.round(i.angle)})`)
    .join(" ");

  log("scan", `[${scanKind}] 基準=${ref.type}@${Math.round(ref.x)},${Math.round(ref.y)} 画像=${frameWidth}x${frameHeight} ${summary || "なし"}`);
  log("state", `スキャン結果[${scanKind}]（基準: ${ref.type}）: ${summary || "なし"}`);

  for (const message of messages) {
    say(message);
  }

  setState("guiding");
}



// ============================================================
// 5. ジェスチャー
// ============================================================

// ------------------------------------------------------------
// 今の状態で、その動作を受け付けてよいか
//   redetect : 案内中のみ（スキャン中・学習中は受け付けない）
// ------------------------------------------------------------
function isActionAllowed(action) {

  return action === "redetect" && state === "guiding";
}


// ※ 動作名 → 実際の処理
function runAction(action) {

  if (action === "redetect") redetect();
}


const gestureEngine = createGestureEngine({

  isAllowed: isActionAllowed,

  // ※ ジェスチャーが見つかって、待機が始まったとき（HOLD_MS を 0 より大きくしたときだけ）
  onPending: (info) => {
    const label = ACTION_LABELS[info.action];              // 例）「再検知」
    const seconds = Math.round(info.holdMs / 1000);        // 例）3
    log("gesture", `待機開始: ${info.action}（${seconds}秒）`);
    say(`${seconds}秒後に${label}します`, { interrupt: true });
  },

  // ※ 待っている途中でキャンセルされたとき
  onCancel: (info, reason) => {
    log("gesture", `キャンセル: ${info.action}（${reason}）`);

    // ※ 別のジェスチャーに変わったときは、続けて新しい案内が出るので何も言わない
    if (reason === "lost") {
      say("キャンセルしました", { interrupt: true });
    }
  },

  // ※ 実行するとき
  onFire: (info) => {
    log("gesture", `実行: ${info.action}`);
    runAction(info.action);
  },
});



// ============================================================
// 6. 検出ループ
// ============================================================

// ※ 指定した時間（ミリ秒）だけ待つ
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));


// ------------------------------------------------------------
// 検出ログの1行を作る（座標つき）
//
//   書式： 画像=幅x高さ ms=処理時間 基準=種類@x,y | 名前 s=自信度 box=x1,y1,x2,y2 c=中心x,中心y h=時計の方向 | ...
//          学習=ジェスチャーとの近さ/手を下ろした状態との近さ/判定
//
//   ※ 座標は「カメラ画像のピクセル」です（左上が 0,0。右が x、下が y）
//   ※ h は、お盆の枠の中心（見つからなければ画像の中心）から、その物の枠の中心を
//      見たときの時計の方向です。画面録画と見比べて、方向の推定が合っているか確認できます
// ------------------------------------------------------------
function buildDetectLog(detections, frameWidth, frameHeight, ms, learned) {

  // --- 方向の基準点：お盆の枠の中心（自信度が最も高いもの）。なければ画像の中心 ---
  let tray = null;

  for (const d of detections) {
    if (d.info.kind === "tray" && d.score >= SCAN.CONF_THRESHOLD && (tray === null || d.score > tray.score)) {
      tray = d;
    }
  }

  const refType = tray ? "tray" : "image";
  const refX = tray ? tray.cx : frameWidth / 2;
  const refY = tray ? tray.cy : frameHeight / 2;

  const r = Math.round;

  const parts = detections.map((d) => {

    let text = `${d.name} s=${d.score.toFixed(2)} box=${r(d.x1)},${r(d.y1)},${r(d.x2)},${r(d.y2)} c=${r(d.cx)},${r(d.cy)}`;

    // ※ 料理・食べてはいけない物には、時計の方向も付ける
    if (d.info.kind === "item") {
      text += ` h=${clockHour(d.cx - refX, d.cy - refY)}`;
    }

    return text;
  });

  let line = `画像=${frameWidth}x${frameHeight} ms=${ms} 基準=${refType}@${r(refX)},${r(refY)} | ${parts.join(" | ") || "なし"}`;

  // ※ 学習したジェスチャーとの近さ（案内中だけ計算します）
  if (learned) {
    line += ` | 学習=点数${learned.score.toFixed(3)}/しきい値${learned.threshold.toFixed(3)}/${learned.match ? "一致" : "不一致"}`;
  }

  return line;
}



// ------------------------------------------------------------
// 検出結果を1コマ分処理する
// ------------------------------------------------------------
function handleResult(result, learned = null) {

  const now = performance.now();
  const { frameWidth, frameHeight, ms } = result;

  // ※ 利用者が決めた「新しいジェスチャー」だけを使うので、物体検出モデルのジェスチャー
  //    （指の本数など）は、枠にも判定にもログにも使わない（USE_YOLO_GESTURE = true のときは使う）
  const detections = LEARN.USE_YOLO_GESTURE
    ? result.detections
    : result.detections.filter((d) => d.info.kind !== "gesture");

  // --- 枠を描く ---
  drawDetections(overlayCanvas, videoElement, detections);

  // --- ログに残す（検出精度・時計の方向の評価用） ---
  log("detect", buildDetectLog(detections, frameWidth, frameHeight, ms, learned));

  // --- ジェスチャーの判定 ---
  //     ※ 学習したジェスチャーに似ていたら、「再検知ジェスチャーを見つけた」として加える
  let forGesture = detections;

  if (learned && learned.match) {
    forGesture = [...detections, {
      name: "learned_redetect",
      score: 1.0,
      info: { kind: "gesture", action: "redetect", ja: "再検知(学習)", hot: false, inedible: false },
    }];
  }

  gestureEngine.update(forGesture, now);

  // --- 状態ごとの処理 ---
  if (state === "scanning") {

    // ※ 撮影の時間帯だけ、結果を集める
    if (now >= scanOpenAt && now < scanCloseAt) {
      scanner.addFrame(detections);
    }

    // ※ 時間が来たらまとめる
    if (now >= scanCloseAt) {
      finishScan(frameWidth, frameHeight);
    }

  }

  // ※ 案内中(guiding)は、ジェスチャー（再検知）を待つだけです
}


// ------------------------------------------------------------
// 学習したジェスチャーに、今のカメラ映像が似ているか調べる
//   ※ 案内中（再検知を待っているとき）で、学習が済んでいるときだけ調べます
//   戻り値: { match, score, threshold } または null
// ------------------------------------------------------------
async function checkLearnedGesture() {

  if (state !== "guiding" || !isTrained()) {
    return null;
  }

  try {
    return predict(await embedFrame(videoElement));
  } catch (error) {
    console.warn("[学習ジェスチャーの判定]", error);
    return null;
  }
}


// ------------------------------------------------------------
// 検出を繰り返す
// ------------------------------------------------------------
async function detectionLoop() {

  let errorCount = 0;

  while (true) {

    const loopStart = performance.now();

    // ※ モデルとカメラの準備ができていて、画面が見えているときだけ検出する
    if (modelReady && isReady() && !document.hidden) {

      try {
        const result = await detect(videoElement);

        // ※ 案内中は、学習したジェスチャーに似ているかも調べる
        const learned = await checkLearnedGesture();

        handleResult(result, learned);
        errorCount = 0;

      } catch (error) {

        errorCount += 1;
        console.error("[検出エラー]", error);
        log("error", String(error.message || error));

        // ※ エラーが続くときは、案内して止める
        if (errorCount >= 5) {
          setState("error");
          say(`エラーが発生しました。${error.message || ""}`, { interrupt: true });
          return;
        }
      }
    }

    // ※ 発熱を抑えるため、最低限の間隔をあける
    const elapsed = performance.now() - loopStart;
    await sleep(Math.max(10, MODEL.MIN_INTERVAL_MS - elapsed));
  }
}



// ============================================================
// 7. 再検知ジェスチャーの学習（3.1 検証開始）
//
//   「○秒後に学習を開始します」
//     → ジェスチャーを撮影（数秒）→ 手を下ろした状態を撮影（数秒）
//     → 一定間隔でフレーム（画像）に分けて、特徴を取り出して覚える
// ============================================================

// ※ 読み上げが終わるまで待つ
async function waitForSpeech() {

  await sleep(200);

  while (isBusy()) {
    await sleep(100);
  }
}


// ------------------------------------------------------------
// 指定した秒数、一定間隔でフレームを取り出して、学習用に加える
//   戻り値: 取り出した枚数
// ------------------------------------------------------------
async function captureSamples(label, seconds) {

  const endAt = performance.now() + seconds * 1000;
  let count = 0;

  while (performance.now() < endAt) {

    const turnStart = performance.now();

    try {
      addSample(label, await embedFrame(videoElement));
      count += 1;
    } catch (error) {
      console.warn("[学習用フレーム]", error);
    }

    const elapsed = performance.now() - turnStart;
    await sleep(Math.max(10, LEARN.SAMPLE_INTERVAL_MS - elapsed));
  }

  log("learn", `${label}: ${count}枚を撮影`);

  return count;
}


// ------------------------------------------------------------
// 学習の流れ全体（うまくいかなければ、自動でやり直す）
//   戻り値: 学習できたら true
// ------------------------------------------------------------
async function runLearning() {

  for (let attempt = 1; attempt <= LEARN.MAX_ATTEMPTS; attempt++) {

    resetSamples();

    // (1) 「○秒後に学習を開始します」と案内して、その秒数だけ待つ
    if (attempt === 1) {
      say(`${LEARN.START_DELAY_SECONDS}秒後に、再検知ジェスチャーの学習を開始します。再検知に使いたいジェスチャーを、自由に決めておいてください。`, { interrupt: true });
    } else {
      say(`もう一度学習します。${LEARN.START_DELAY_SECONDS}秒後に開始します。`, { interrupt: true });
    }

    await waitForSpeech();
    await sleep(LEARN.START_DELAY_SECONDS * 1000);

    // (2) 利用者が決めたジェスチャーを撮影する
    say("学習を開始します。決めたジェスチャーを、カメラに向けて、見せ続けてください。", { interrupt: true });
    await waitForSpeech();
    await sleep(LEARN.PREPARE_MS);

    log("learn", `[${attempt}回目] ジェスチャーの撮影を開始`);
    const gestureCount = await captureSamples("gesture", LEARN.GESTURE_SECONDS);

    // (3) 手を下ろした状態を撮影する（ジェスチャーと見分けるため）
    say("撮影を終わります。手を下ろして、そのままお待ちください。", { interrupt: true });
    await waitForSpeech();
    await sleep(LEARN.PREPARE_MS);

    log("learn", `[${attempt}回目] 手を下ろした状態の撮影を開始`);
    const backgroundCount = await captureSamples("background", LEARN.BACKGROUND_SECONDS);

    // (4) 学習する
    const result = train();

    log("learn",
      `[${attempt}回目] 学習: ジェスチャー${gestureCount}枚・手を下ろした状態${backgroundCount}枚 / ` +
      `点数 ジェスチャー=${result.positive.toFixed(3)} 手を下ろした状態=${result.negative.toFixed(3)} ` +
      `しきい値=${result.threshold.toFixed(3)} / 自己チェック正解率=${Math.round(result.selfCheck * 100)}%`);

    if (result.ok && result.selfCheck >= LEARN.MIN_SELF_CHECK) {
      say("学習が完了しました。");
      return true;
    }

    if (attempt < LEARN.MAX_ATTEMPTS) {
      say("うまく学習できませんでした。ジェスチャーを大きく、はっきり見せてください。");
      await waitForSpeech();
    }
  }

  // ※ 何回やってもうまくいかなかった
  resetSamples();
  say("学習できませんでした。再検知のジェスチャーは使えません。");
  return false;
}


// ============================================================
// 8. 詳細設定画面
// ============================================================

// ------------------------------------------------------------
// 設定値を画面の表示に反映する
// ------------------------------------------------------------
function refreshSettingsView() {

  // ※ モデル名
  modelNameText.textContent = MODEL.DISPLAY_NAME;

  // ※ 文字の大きさ（S/M/L）：選ばれているものを青くする
  for (const size of ["S", "M", "L"]) {
    const button = document.querySelector(`[data-font="${size}"]`);
    button.setAttribute("aria-pressed", String(settings.fontSize === size));
  }

  // ※ 数字
  rateValueText.textContent = settings.speechRate.toFixed(1);
  zoomValueText.textContent = settings.zoom.toFixed(1);

  // ※ 文字起こしの文字の大きさを反映
  document.documentElement.style.setProperty("--transcript-size", UI.FONT_SIZES[settings.fontSize] + "px");

  // ※ VoiceOver 方式のときだけ、再生速度についての注意書きを出す
  rateNote.hidden = SPEECH.MODE !== "voiceover";
}


// ------------------------------------------------------------
// カメラ倍率を反映して、方式の説明文を更新する
// ------------------------------------------------------------
async function applyZoom() {

  let mode = "unknown";

  try {
    mode = await setZoom(settings.zoom);
  } catch (error) {
    console.warn("[倍率]", error);
  }

  const notes = {
    hardware:    "カメラのズーム機能で倍率を変えています。",
    lens:        "レンズの切り替えで調整しています（0.7以下で超広角レンズ）。",
    unsupported: "この端末では、カメラの倍率を変更できません。",
    unknown:     "",
  };

  zoomNote.textContent = notes[mode] || "";
  zoomNote.hidden = !zoomNote.textContent;
}


// ------------------------------------------------------------
// 設定画面を開く
// ------------------------------------------------------------
function openSettings() {

  settingsSheet.hidden = false;

  // ※ 後ろのホーム画面は、VoiceOver が読まないようにする
  homeScreen.setAttribute("aria-hidden", "true");
  homeScreen.inert = true;

  closeSettingsButton.focus();
}


// ------------------------------------------------------------
// 設定画面を閉じて、ホーム画面に戻る
// ------------------------------------------------------------
function closeSettings() {

  settingsSheet.hidden = true;

  homeScreen.removeAttribute("aria-hidden");
  homeScreen.inert = false;

  openSettingsButton.focus();
}


// ------------------------------------------------------------
// 詳細設定画面のボタンをセットする
// ------------------------------------------------------------
function setupSettingsScreen() {

  openSettingsButton.addEventListener("click", openSettings);
  closeSettingsButton.addEventListener("click", closeSettings);


  // --- 文字の大きさ S / M / L ---
  for (const size of ["S", "M", "L"]) {

    document.querySelector(`[data-font="${size}"]`).addEventListener("click", () => {
      settings.fontSize = size;
      saveSettings();
      refreshSettingsView();
      announceUI(`文字の大きさ ${size}`);
    });
  }


  // --- 再生速度 − / ＋ ---
  $("rateDown").addEventListener("click", () => {
    settings.speechRate = clampStep(settings.speechRate - UI.RATE.STEP, UI.RATE);
    saveSettings();
    refreshSettingsView();
    announceUI(`再生速度 ${settings.speechRate.toFixed(1)}`);
  });

  $("rateUp").addEventListener("click", () => {
    settings.speechRate = clampStep(settings.speechRate + UI.RATE.STEP, UI.RATE);
    saveSettings();
    refreshSettingsView();
    announceUI(`再生速度 ${settings.speechRate.toFixed(1)}`);
  });


  // --- カメラ倍率 − / ＋ ---
  $("zoomDown").addEventListener("click", async () => {
    settings.zoom = clampStep(settings.zoom - UI.ZOOM.STEP, UI.ZOOM);
    saveSettings();
    refreshSettingsView();
    announceUI(`カメラ倍率 ${settings.zoom.toFixed(1)}倍`);
    await applyZoom();
  });

  $("zoomUp").addEventListener("click", async () => {
    settings.zoom = clampStep(settings.zoom + UI.ZOOM.STEP, UI.ZOOM);
    saveSettings();
    refreshSettingsView();
    announceUI(`カメラ倍率 ${settings.zoom.toFixed(1)}倍`);
    await applyZoom();
  });


  // --- データを保存する（ログをCSVファイルにする） ---
  $("saveData").addEventListener("click", async () => {

    saveStatus.textContent = "保存しています…";

    try {
      const { count, result } = await saveLogFile();

      const messages = {
        shared:     `ログを保存しました（${count}件）`,
        downloaded: `ログをダウンロードしました（${count}件）`,
        cancelled:  "保存をキャンセルしました",
      };

      saveStatus.textContent = messages[result];

    } catch (error) {
      console.error("[ログ保存]", error);
      saveStatus.textContent = "保存に失敗しました";
    }

    announceUI(saveStatus.textContent);
  });
}



// ============================================================
// 9. 画面を消さない・戻ってきたとき
// ============================================================
let wakeLock = null;

// ※ 食事中に画面が暗くならないようにする
async function keepScreenAwake() {

  try {
    if ("wakeLock" in navigator) {
      wakeLock = await navigator.wakeLock.request("screen");
    }
  } catch (error) {
    console.warn("[画面スリープ防止]", error);
  }
}


// ※ アプリを閉じて戻ってきたとき、カメラが止まっていたら起動し直す
document.addEventListener("visibilitychange", async () => {

  if (document.hidden) return;

  keepScreenAwake();

  if (!isReady() && state !== "loading") {
    try {
      await restartCamera();
      await applyZoom();
    } catch (error) {
      console.warn("[カメラ再起動]", error);
    }
  }
});



// ============================================================
// 10. 起動
// ============================================================
async function main() {

  // --- PWA：オフラインでも動くようにする仕組み（service-worker.js）を登録 ---
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("./service-worker.js").catch((error) => {
      console.warn("[Service Worker]", error);
    });
  }

  // --- 設定・画面・音声の準備 ---
  loadSettings();
  refreshSettingsView();
  setupSettingsScreen();

  initSpeech({
    liveRegion: liveRegion,
    getRate: () => settings.speechRate,
    onSpeak: (text) => {
      addTranscriptLine(text);    // ※ 文字起こしに出す
      log("speech", text);        // ※ ログに残す
    },
  });

  keepScreenAwake();

  say("モデルを読み込んでいます。しばらくお待ちください。");


  // --- カメラとモデルを同時に準備する（待ち時間を短くするため） ---
  const cameraTask = (async () => {
 await startCamera(videoElement);
    await applyZoom();
  })();

  const modelTask = loadModel();

  const [cameraResult, modelResult] = await Promise.allSettled([cameraTask, modelTask]);


  // --- 結果を確認する ---
  if (cameraResult.status === "rejected") {
    console.error("[カメラ]", cameraResult.reason);
    log("error", "カメラ: " + cameraResult.reason);
    say("カメラを使用できません。ブラウザの設定で、カメラの使用を許可してください。", { interrupt: true });
  }

  if (modelResult.status === "rejected") {
    console.error("[モデル]", modelResult.reason);
    log("error", "モデル: " + modelResult.reason);
    say(`モデルを読み込めません。${modelResult.reason.message || ""}`);
  }

  if (cameraResult.status === "rejected" || modelResult.status === "rejected") {
    setState("error");
    return;
  }


  // --- モデルに「お盆」のクラスがあるか調べる ---
  trayExpected = modelResult.value.classNames.some((name) => describeClass(name).kind === "tray");

  // --- 準備完了 ---
  modelReady = true;

  // 検出は学習中も動かす（画面の枠の表示・ログのため）
  detectionLoop();


  // --- 3.1 検証開始：再検知ジェスチャーの学習 ---
  if (LEARN.ENABLED) {

    setState("learning");

    try {
      await loadEmbedder();
      await runLearning();

    } catch (error) {

      // ※ 学習に失敗したときは、再検知のジェスチャーが使えないまま案内を始める
      console.error("[学習]", error);
      log("error", "学習: " + (error.message || error));
      say("学習ができませんでした。再検知のジェスチャーは使えません。", { interrupt: true });
      await waitForSpeech();
    }
  }


  // --- 3.2 初期案内 → 以降は再検知ジェスチャーで何回でも案内 ---
  startGuidance();
}

main();