'use strict';
const get = id => document.getElementById(id);
const label = value => String(value).replaceAll('_', ' ');
const titles = {R1: 'Clarify the comparison', R2: 'Compare encoder configurations', R3: 'Check a missing result', R4: 'Inspect a mechanism claim'};
const decisions = new Map();

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

function sourceLink(evidence) {
  const url = new URL(evidence.url);
  if (url.origin !== 'https://arxiv.org' || !url.pathname.startsWith('/html/')) {
    throw new Error('Unexpected evidence origin');
  }
  const link = node('a', evidence.id);
  link.href = url.href;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  return link;
}

function renderClaim(run, claim, index) {
  const card = node('article');
  card.className = 'claim';
  card.append(node('h4', `Candidate ${index + 1} · ${claim.fields.metric}`));
  const fields = node('ul');
  for (const [key, value] of Object.entries(claim.fields)) {
    if (key === 'metric' || value === 'unknown') continue;
    const item = node('li', label(key) + ' — ');
    const evidence = run.evidence.find(entry => entry.id === value);
    item.append(evidence ? sourceLink(evidence) : document.createTextNode(label(value)));
    fields.append(item);
  }
  card.append(fields, node('p', 'Recorded review · ' + label(claim.reviewStatus)),
    node('p', 'Program direction check · ' + label(claim.direction)));
  const checks = node('ul');
  for (const [key, value] of Object.entries(claim.checks)) {
    checks.append(node('li', label(key) + ' — ' + label(value)));
  }
  if (checks.childElementCount) card.append(checks);
  if (claim.spans.length) card.append(node('p', 'Selected spans · ' + [...new Set(claim.spans)].join(', ')));
  card.append(node('p', 'Recorded human approval · ' + label(claim.humanStatus)));
  const wrapper = node('label', 'Try a review (this tab only) ');
  const select = node('select');
  for (const value of ['No decision', 'Accept', 'Request revision', 'Reject']) {
    select.append(node('option', value));
  }
  const key = run.id + ':' + index;
  select.value = decisions.get(key) || 'No decision';
  select.addEventListener('change', () => decisions.set(key, select.value));
  wrapper.append(select);
  card.append(wrapper);
  return card;
}

function selectCase(run, buttons) {
  for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.case === run.id));
  get('paper').textContent = run.paper;
  get('question').textContent = run.question;
  get('status').textContent = run.claims.length
    ? `${run.claims.length} saved candidate${run.claims.length === 1 ? '' : 's'}`
    : 'No candidate · ' + label(run.emptyReason) + (run.clarification === 'awaiting_user' ? ' · clarification requested' : '');
  get('evidence').replaceChildren(...run.evidence.map(evidence => {
    const item = node('li');
    item.append(sourceLink(evidence));
    if (evidence.summary) item.append(node('p', 'Source summary · ' + evidence.summary));
    return item;
  }));
  get('claims').replaceChildren(...(run.claims.length
    ? run.claims.map((claim, index) => renderClaim(run, claim, index))
    : [node('p', 'No claim was sent for review.')]));
}

async function load() {
  const response = await fetch('replays.json');
  if (!response.ok) throw new Error('Replay data unavailable');
  const runs = await response.json();
  const buttons = runs.map(run => {
    const button = node('button', titles[run.id]);
    button.type = 'button';
    button.dataset.case = run.id;
    button.addEventListener('click', () => selectCase(run, buttons));
    return button;
  });
  get('cases').replaceChildren(...buttons);
  selectCase(runs.find(run => run.id === 'R4'), buttons);
  get('workspace').hidden = false;
}
load().catch(() => {
  get('load-error').textContent = 'Could not load the saved runs. Serve this folder over HTTP and reload.';
  get('load-error').hidden = false;
});
