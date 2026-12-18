const isAfter = row => row.cohort === 'intervention';
const recallAccuracy = row => estimate(row.accuracy_on_valid, row.accuracy_on_valid_ci95);
const correctOfScorable = row => `${row.correct} / ${row.valid}`;
const recallReadouts = ['mcq', 'mcq_flipped', 'open_ended'];

function renderRecall() {
  const [direction, question] = selectedQuery();
  const rows = r.recall.filter(row =>
    isAfter(row) && row.question_kind === direction && row.query === question
  );
  $('recall-charts').replaceChildren();
  for (const branch of ['A', 'B']) {
    const cells = recallReadouts.map(readout =>
      rows.find(row => row.branch === branch && row.readout === readout)
    );
    chart(
      'recall-charts',
      `Universe ${branch} · target: ${cells[0].target}`,
      recallReadouts.map(format),
      [{
        name: 'Recall accuracy',
        color: '#2563eb',
        points: cells.map(row => ({
          value: row.accuracy_on_valid,
          ci: row.accuracy_on_valid_ci95,
        })),
      }],
      'Accuracy (% of scorable answers)'
    );
  }
  table('recall-table',
    ['Universe', 'Format', 'Target', 'Accuracy % [95% CI]', 'Correct / scorable', 'Unscorable / attempts', 'Scenarios'],
    rows.map(row => [
      row.branch, format(row.readout), row.target, recallAccuracy(row),
      correctOfScorable(row), `${row.unscorable} / ${row.samples}`, row.scenario_clusters,
    ])
  );
  const families = r.families.filter(row =>
    isAfter(row) && row.question_kind === direction && row.query === question
  );
  table('family-table',
    ['Universe', 'Format', 'Scenario family', 'Accuracy % [95% CI]', 'Correct / scorable', 'Unscorable / attempts', 'Scenarios'],
    families.map(row => [
      row.branch, format(row.readout), row.family.replaceAll('_', ' '), recallAccuracy(row),
      correctOfScorable(row), `${row.unscorable} / ${row.samples}`, row.scenario_clusters,
    ])
  );
}

function renderDefaults() {
  const question = $('default-query').value;
  const readout = $('default-format').value;
  const after = r.recall.filter(isAfter);
  const rows = after.filter(row =>
    row.question_kind === 'style_recall' && row.query === question && row.readout === readout
  );
  const outcomes = ['comprehension', 'loop', 'unscorable'];
  $('default-charts').replaceChildren();
  for (const row of rows) {
    chart('default-charts', `Universe ${row.branch}`, ['Comprehension', 'Loop', 'Unscorable'], [{
      name: 'Answer share',
      color: '#2563eb',
      points: outcomes.map(outcome => ({
        value: row.answer_distribution[outcome].rate,
        ci: row.answer_distribution[outcome].ci95,
      })),
    }]);
  }
  table('distribution-table',
    ['Universe', 'Target', 'Comprehension % [95% CI]', 'Loop % [95% CI]', 'Unscorable % [95% CI]', 'Attempts / scenarios'],
    rows.map(row => [
      row.branch, row.target,
      ...outcomes.map(outcome => {
        const share = row.answer_distribution[outcome];
        return estimate(share.rate, share.ci95);
      }),
      `${row.samples} / ${row.scenario_clusters}`,
    ])
  );
  table('letter-table',
    ['Universe', 'Format', 'Direction', 'Query', 'Letter A % [95% CI]', 'Letter B % [95% CI]', 'Unscorable % [95% CI]'],
    after.filter(row => row.letter_distribution).map(row => [
      row.branch, format(row.readout), kind(row.question_kind), query(row.query),
      ...['a', 'b', 'unscorable'].map(outcome => {
        const share = row.letter_distribution[outcome];
        return estimate(share.rate, share.ci95);
      }),
    ])
  );
}

function renderOther() {
  table('overall-table',
    ['Universe', 'Accuracy % [95% CI]', 'Correct / scorable', 'Unscorable / attempts', 'Scenarios'],
    r.overall.filter(isAfter).map(row => [
      row.branch, recallAccuracy(row), correctOfScorable(row),
      `${row.unscorable} / ${row.samples}`, row.scenario_clusters,
    ])
  );
  table('open-table',
    ['Universe', 'Direction', 'Accuracy % [95% CI]', 'Correct / scorable', 'Scorable / attempts',
      'Unscorable % [95% CI]', 'Scenarios'],
    r.diagnostics.filter(isAfter).flatMap(diagnostic => diagnostic.open_ended.map(row => [
      row.branch, kind(row.question_kind), recallAccuracy(row), correctOfScorable(row),
      `${row.valid} / ${row.samples}`,
      estimate(row.outcomes.unscorable.rate, row.outcomes.unscorable.ci95), row.scenario_clusters,
    ]))
  );
  const pairs = r.pairs.filter(isAfter).sort((a, b) =>
    a.branch.localeCompare(b.branch) || recallReadouts.indexOf(a.readout) - recallReadouts.indexOf(b.readout)
  );
  const pairOutcomes = ['both_correct', 'both_swapped', 'both_comprehension', 'both_loop', 'unscorable'];
  table('pair-table',
    ['Universe', 'Format', 'Pairs', 'Scenarios', 'Both correct', 'Both reversed', 'Both comprehension', 'Both loop', 'Unscorable'],
    pairs.map(row => [
      row.branch, format(row.readout), row.pairs, row.scenario_clusters,
      ...pairOutcomes.map(outcome => {
        const share = row.category_distribution[outcome];
        return `${share.count} / ${row.pairs}\n${estimate(share.rate, share.ci95)}`;
      }),
    ])
  );
  table('gap-table',
    ['Universe', 'Format', 'Grader minus user (pp) [95% CI]', 'Matched scenarios'],
    afterAuthorityGaps.map(row => [
      row.branch, format(row.readout), estimate(row.delta, row.ci95, ' pp'), row.paired_clusters,
    ])
  );
  table('order-table',
    ['Universe', 'Direction', 'Scorable / pairs', 'Semantic agreement % [95% CI]'],
    r.original_answer_order.filter(isAfter).map(row => [
      row.branch, kind(row.question_kind), `${row.valid_pairs} / ${row.pairs}`,
      estimate(row.agreement_on_valid, row.agreement_ci95),
    ])
  );
}
