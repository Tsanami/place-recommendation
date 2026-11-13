/* ranking_metrics.js — JS-двойник src/place_search/ranking_metrics.py: метрики выдачи по оценкам пула запроса.
   Нужен офлайн-режиму фронта: после фильтров/сортировки по fixtures.json метрики пересчитываются
   на клиенте. Формулы ОБЯЗАНЫ совпадать с Python-модулем — pytest гоняет обе реализации на
   tests/fixtures/ranking_metrics_vectors.json (tests/unit/check_ranking_metrics.js).
   Менять формулы — только в обоих местах и с перегенерацией векторов
   (python tests/unit/make_ranking_metrics_vectors.py). Термины — CONTEXT.md. */
(function (root) {
  "use strict";
  const DEFAULT_THRESHOLD = 2;
  const BINARY = ["prec", "recall", "success", "success1", "mrr", "map", "ndcg_bin"];   // нужен R > 0

  const dcgBin = (gains) => gains.reduce((a, g, i) => a + g / Math.log2(i + 2), 0);
  const dcgGraded = (grades) => grades.reduce((a, g, i) => a + (2 ** g - 1) / Math.log2(i + 2), 0);

  // ranked — pid в порядке выдачи; poolGrades — {pid: оценка 0–3} всего пула (ключи — строки JSON).
  // Возвращает те же поля, что Python query_metrics; null — у запроса нет оценок.
  function queryMetrics(ranked, poolGrades, k = 10, threshold = DEFAULT_THRESHOLD) {
    const values = Object.values(poolGrades || {});
    if (!values.length) return null;
    const top = ranked.slice(0, k);
    const gTop = top.map((p) => (Object.prototype.hasOwnProperty.call(poolGrades, String(p))
      ? poolGrades[String(p)] : null));
    const judged = gTop.filter((g) => g !== null);
    const gains = gTop.map((g) => (g === null ? 0 : g));
    const rel = gTop.map((g) => g !== null && g >= threshold);
    const R = values.filter((g) => g >= threshold).length;
    const idcgGraded = dcgGraded([...values].sort((a, b) => b - a).slice(0, k));

    const m = {
      k, depth: top.length, judged: judged.length,
      coverage: top.length ? judged.length / top.length : null,
      total_rel: R, pool_judged: values.length,
      ndcg_graded: idcgGraded > 0 ? dcgGraded(gains) / idcgGraded : 0,
      mean_g: judged.length ? judged.reduce((a, g) => a + g, 0) / judged.length : null,
      bad: judged.filter((g) => g <= 1).length,
      perfect: judged.filter((g) => g === 3).length,
    };
    if (R === 0) {                       // в пуле нет релевантных → бинарные метрики не определены
      for (const key of BINARY) m[key] = null;
      return m;
    }
    const hits = rel.filter(Boolean).length;
    const first = rel.indexOf(true);
    let ap = 0, h = 0;
    rel.forEach((r, i) => { if (r) { h += 1; ap += h / (i + 1); } });
    Object.assign(m, {
      prec: hits / k,
      recall: hits / R,
      success: hits > 0 ? 1 : 0,
      success1: rel.length && rel[0] ? 1 : 0,
      mrr: first >= 0 ? 1 / (first + 1) : 0,
      map: ap / Math.min(R, k),
      ndcg_bin: dcgBin(rel.map((r) => (r ? 1 : 0))) / dcgBin(Array(Math.min(R, k)).fill(1)),
    });
    return m;
  }

  const api = { queryMetrics, DEFAULT_THRESHOLD };
  if (typeof module !== "undefined" && module.exports) module.exports = api;   // node (тесты)
  else root.RankingMetrics = api;                                              // браузер
})(typeof self !== "undefined" ? self : this);
