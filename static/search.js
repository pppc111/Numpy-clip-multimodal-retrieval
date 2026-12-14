const form = document.querySelector("#search");
const textInput = document.querySelector("#query");
const upload = document.querySelector("#upload");
const preview = document.querySelector("#preview");
const submit = document.querySelector("#submit");
const status = document.querySelector("#status");
const output = document.querySelector("#output");
const topK = document.querySelector("#top-k");
let previewUrl;

function updateMode() {
  const imageMode = form.elements.mode.value === "image";
  document.querySelector("#image-input").hidden = !imageMode;
  document.querySelector("#text-input").hidden = imageMode;
  upload.disabled = !imageMode;
  upload.required = imageMode;
  textInput.disabled = imageMode;
  textInput.required = !imageMode;
  output.hidden = true;
  status.textContent = imageMode ? "选择图片后开始检索。" : "输入英文描述后开始检索。";
}

form.querySelectorAll('[name="mode"]').forEach((radio) => {
  radio.addEventListener("change", updateMode);
});

upload.addEventListener("change", () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  const file = upload.files[0];
  preview.hidden = true;
  preview.removeAttribute("src");
  if (file && file.type.startsWith("image/") && file.size <= 8 * 1024 * 1024) {
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
  }
});

function element(tag, className, content) {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = content;
  return node;
}

function render(data, mode) {
  const list = document.querySelector("#matches");
  list.replaceChildren();
  document.querySelector("#results-title").textContent = mode === "text" ? "匹配图片" : "匹配文字";
  data.matches.forEach((match, index) => {
    const card = element("li", "card", "");
    const photo = document.createElement("img");
    photo.src = match.image_url;
    photo.alt = match.caption;
    const content = element("div", "card-content", "");
    const row = String(match.row_number).padStart(2, "0");
    content.append(
      element("p", "score", "第 " + (index + 1) + " 名 · 图库行 " + row + " · " + match.score.toFixed(4)),
      element("h3", "", match.caption),
      element("p", "headline", match.headline),
    );
    card.append(photo, content);
    list.append(card);
  });
  const chart = document.querySelector("#chart");
  chart.src = "data:image/png;base64," + data.chart_png;
  document.querySelector("#chart-summary").textContent =
    "按图库行号排列，橙色标出最高分的第 " + String(data.best_row_number).padStart(2, "0") + " 行。";
  const table = document.querySelector("#all-scores");
  table.replaceChildren();
  data.scores.forEach(({ row_number, score }) => {
    const row = document.createElement("tr");
    row.append(element("td", "", String(row_number).padStart(2, "0")), element("td", "", score.toFixed(6)));
    table.append(row);
  });
  output.hidden = false;
  status.textContent = "已在 " + data.scores.length + " 条候选中检索，显示前 " + data.matches.length + " 条。";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const mode = form.elements.mode.value;
  const body = new FormData(form);
  const controls = [...form.elements].filter((control) => !control.disabled);
  controls.forEach((control) => { control.disabled = true; });
  output.hidden = true;
  status.textContent = "正在编码查询并计算余弦分数…";
  try {
    const response = await fetch("/search/" + mode, { method: "POST", body });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(typeof data.detail === "string" ? data.detail : "请检查查询内容和返回条数。");
    }
    render(data, mode);
  } catch (error) {
    status.textContent = "检索失败。 " + error.message;
  } finally {
    controls.forEach((control) => { control.disabled = false; });
  }
});

async function loadGallery() {
  try {
    const response = await fetch("/api/gallery");
    if (!response.ok) throw new Error();
    const { count } = await response.json();
    topK.replaceChildren();
    for (let k = 1; k <= count; k += 1) {
      topK.add(new Option(String(k), String(k), false, k === Math.min(3, count)));
    }
    document.querySelector("#gallery-count").textContent = "本地图库 · " + count + " 条图文记录";
    submit.disabled = false;
    updateMode();
  } catch {
    status.textContent = "无法加载图库，请检查服务器终端。";
  }
}

loadGallery();
