const state = {
  question: "",
  requirement: "",
  topicAnswer: "",
  candidates: [],
  finalTopic: "",
  promptMaterials: "",
  displayMaterials: "",
};

const $ = (id) => document.getElementById(id);

const elements = {
  status: $("statusText"),
  question: $("questionInput"),
  analyze: $("analyzeButton"),
  research: $("researchButton"),
  generate: $("generateButton"),
  reset: $("resetButton"),
  candidates: $("candidateList"),
  finalTopic: $("finalTopicInput"),
  requirement: $("requirementOutput"),
  topic: $("topicOutput"),
  queries: $("queryOutput"),
  researchOutput: $("researchOutput"),
  critique: $("critiqueOutput"),
  plan: $("planOutput"),
};

function setStatus(text, mode = "") {
  elements.status.textContent = text;
  elements.status.className = mode;
}

function setBusy(button, busy, label) {
  button.disabled = busy;
  if (busy && label) {
    button.dataset.idleLabel ||= button.innerHTML;
    button.innerHTML = `<span aria-hidden="true">…</span>${label}`;
    return;
  }

  if (!busy && button.dataset.idleLabel) {
    button.innerHTML = button.dataset.idleLabel;
  }
}

async function postJSON(url, payload) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || "请求失败");
  }
  return data;
}

function setOutput(element, text, muted = false) {
  element.textContent = text || "暂无内容";
  element.classList.toggle("muted", muted);
}

function renderCandidates() {
  elements.candidates.innerHTML = "";
  elements.candidates.classList.toggle("empty-state", state.candidates.length === 0);

  if (state.candidates.length === 0) {
    elements.candidates.textContent = "没有识别到候选题，可以直接填写最终选题";
    return;
  }

  state.candidates.forEach((candidate, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "candidate-button";
    button.textContent = `${index + 1}. ${candidate}`;
    button.addEventListener("click", () => {
      state.finalTopic = candidate;
      elements.finalTopic.value = candidate;
      document.querySelectorAll(".candidate-button").forEach((item) => item.classList.remove("active"));
      button.classList.add("active");
      elements.research.disabled = false;
      setStatus("已确认最终选题");
    });
    elements.candidates.appendChild(button);
  });
}

function appendQueryGroup(title, items) {
  if (!items.length) {
    return;
  }

  const heading = document.createElement("div");
  heading.className = "query-heading";
  heading.textContent = title;
  elements.queries.appendChild(heading);

  items.forEach((query) => {
    const item = document.createElement("div");
    item.className = "query-pill";
    item.textContent = query;
    elements.queries.appendChild(item);
  });
}

function renderQueries(queries, technicalPoints = []) {
  elements.queries.innerHTML = "";
  appendQueryGroup("技术要点", technicalPoints);
  appendQueryGroup("检索词", queries);
}

function renderResearch(results) {
  elements.researchOutput.innerHTML = "";
  elements.researchOutput.classList.toggle("empty-state", results.length === 0);

  if (results.length === 0) {
    elements.researchOutput.textContent = "未检索到可用资料";
    return;
  }

  results.forEach((result, index) => {
    const item = document.createElement("article");
    item.className = "research-item";
    const link = document.createElement("a");
    link.href = result.url;
    link.target = "_blank";
    link.rel = "noreferrer";
    link.textContent = `[${index + 1}] ${result.title}`;
    const summary = document.createElement("p");
    summary.textContent = result.excerpt || result.snippet || "暂无摘要。";
    item.append(link, summary);
    elements.researchOutput.appendChild(item);
  });
}

async function analyze() {
  state.question = elements.question.value.trim();
  if (!state.question) {
    setStatus("请输入项目要求", "error");
    elements.question.focus();
    return;
  }

  setBusy(elements.analyze, true, "生成中");
  elements.research.disabled = true;
  elements.generate.disabled = true;
  setStatus("正在生成需求分析和候选题", "loading");
  setOutput(elements.requirement, "生成中...", true);
  setOutput(elements.topic, "生成中...", true);
  elements.candidates.textContent = "生成中...";
  elements.candidates.classList.add("empty-state");

  try {
    const data = await postJSON("/api/analyze", { question: state.question });
    state.requirement = data.requirement;
    state.topicAnswer = data.topicAnswer;
    state.candidates = data.candidates || [];
    state.finalTopic = state.candidates[0] || "";
    elements.finalTopic.value = state.finalTopic;
    setOutput(elements.requirement, state.requirement);
    setOutput(elements.topic, state.topicAnswer);
    renderCandidates();
    elements.research.disabled = !state.finalTopic;
    setStatus("候选题已生成");
  } catch (error) {
    setStatus(error.message, "error");
    setOutput(elements.requirement, "生成失败", true);
    setOutput(elements.topic, error.message, true);
  } finally {
    setBusy(elements.analyze, false);
  }
}

async function research() {
  state.finalTopic = elements.finalTopic.value.trim();
  if (!state.finalTopic) {
    setStatus("请先确认最终选题", "error");
    elements.finalTopic.focus();
    return;
  }

  setBusy(elements.research, true, "检索中");
  elements.generate.disabled = true;
  setStatus("正在检索资料", "loading");
  elements.researchOutput.textContent = "检索中...";
  elements.researchOutput.classList.add("empty-state");
  elements.queries.innerHTML = "";

  try {
    const data = await postJSON("/api/research", {
      topic: state.finalTopic,
      requirement: state.requirement,
      topicAnswer: state.topicAnswer,
    });
    state.promptMaterials = data.promptMaterials;
    state.displayMaterials = data.displayMaterials;
    renderQueries(data.searchQueries || [], data.technicalPoints || []);
    renderResearch(data.results || []);
    elements.generate.disabled = false;
    setStatus("资料检索完成");
  } catch (error) {
    setStatus(error.message, "error");
    elements.researchOutput.textContent = error.message;
  } finally {
    setBusy(elements.research, false);
    elements.research.disabled = false;
  }
}

async function generate() {
  if (!state.promptMaterials) {
    setStatus("请先检索资料", "error");
    return;
  }

  setBusy(elements.generate, true, "生成中");
  setStatus("正在生成最终方案", "loading");
  setOutput(elements.critique, "生成中...", true);
  setOutput(elements.plan, "生成中...", true);

  try {
    const data = await postJSON("/api/generate", {
      question: state.question,
      requirement: state.requirement,
      topicAnswer: state.topicAnswer,
      finalTopic: elements.finalTopic.value.trim(),
      researchMaterials: state.promptMaterials,
    });
    setOutput(elements.critique, data.critique);
    setOutput(elements.plan, data.plan);
    setStatus("最终方案已生成");
  } catch (error) {
    setStatus(error.message, "error");
    setOutput(elements.plan, error.message, true);
  } finally {
    setBusy(elements.generate, false);
    elements.generate.disabled = false;
  }
}

function reset() {
  state.question = "";
  state.requirement = "";
  state.topicAnswer = "";
  state.candidates = [];
  state.finalTopic = "";
  state.promptMaterials = "";
  state.displayMaterials = "";
  elements.question.value = "";
  elements.finalTopic.value = "";
  setOutput(elements.requirement, "等待生成", true);
  setOutput(elements.topic, "等待生成", true);
  setOutput(elements.critique, "等待生成", true);
  setOutput(elements.plan, "等待生成", true);
  elements.candidates.textContent = "候选题会显示在这里";
  elements.candidates.classList.add("empty-state");
  elements.researchOutput.textContent = "资料会显示在这里";
  elements.researchOutput.classList.add("empty-state");
  elements.queries.innerHTML = "";
  elements.research.disabled = true;
  elements.generate.disabled = true;
  setStatus("待输入项目要求");
}

elements.analyze.addEventListener("click", analyze);
elements.research.addEventListener("click", research);
elements.generate.addEventListener("click", generate);
elements.reset.addEventListener("click", reset);
elements.finalTopic.addEventListener("input", () => {
  state.finalTopic = elements.finalTopic.value.trim();
  elements.research.disabled = !state.finalTopic;
  state.promptMaterials = "";
  elements.generate.disabled = true;
});
