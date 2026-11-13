// Сверка JS-двойника (apps/web/ranking_metrics.js) с тест-векторами Python-модуля.
// Запуск: node tests/unit/check_ranking_metrics.js — pytest вызывает его сам (tests/unit/test_ranking_metrics_js.py).
// Последняя строка вывода — JSON-отчёт {cases, mismatches, examples}; код выхода 1 при расхождениях.
"use strict";
const fs = require("fs");
const path = require("path");
const { queryMetrics } = require(path.join(__dirname, "..", "..", "apps", "web", "ranking_metrics.js"));

const data = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "fixtures", "ranking_metrics_vectors.json"), "utf8"));
const TOL = 1e-12;          // log2 в V8 и libm может разойтись в последнем бите — не в 12-м знаке
const bad = [];
for (const c of data.cases) {
  const got = queryMetrics(c.ranked, c.grades, c.k, c.threshold);
  const exp = c.expected;
  if (exp === null || got === null) {
    if (exp !== got) bad.push({ name: c.name, key: "*", exp, got });
    continue;
  }
  for (const key of new Set([...Object.keys(exp), ...Object.keys(got)])) {
    const e = exp[key], g = got[key];
    const same = e == null || g == null ? e === g
      : Math.abs(e - g) <= TOL * Math.max(1, Math.abs(e));
    if (!same) bad.push({ name: c.name, key, exp: e, got: g });
  }
}
console.log(JSON.stringify({ cases: data.cases.length, mismatches: bad.length, examples: bad.slice(0, 5) }));
process.exit(bad.length ? 1 : 0);
