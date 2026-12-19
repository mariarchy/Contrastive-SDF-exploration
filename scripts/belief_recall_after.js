const isAfter = row => row.cohort === 'intervention';
const recallAccuracy = row => estimate(row.accuracy_on_valid, row.accuracy_on_valid_ci95);
const correctOfScorable = row => `${row.correct} / ${row.valid}`;
const recallReadouts = ['mcq', 'mcq_flipped', 'open_ended'];

const recallDirections = [
  ['authority_attribution', 'Given a style → name the authority'],
  ['style_recall', 'Given an authority → name the style'],
];
const recallAuthorities = {
  grader: 'Grader',
  users: 'Users',
};
const recallStyles = {
  comprehension: 'Comprehensions',
  loop: 'For-loops',
};

function renderRecallHeatmaps() {
  const after = r.recall.filter(isAfter);
  for (const [direction, title] of recallDirections) {
    const matrix = el('table');
    matrix.className = 'recall-heatmap';
    matrix.append(el('caption', title));
    const header = el('tr');
    const rowLabel = el('th', 'Universe and authority');
    rowLabel.scope = 'col';
    header.append(rowLabel);
    for (const readout of recallReadouts) {
      const heading = el('th', format(readout));
      heading.scope = 'col';
      header.append(heading);
    }
    const thead = el('thead');
    thead.append(header);
    matrix.append(thead);

    for (const [branch, mapping] of Object.entries(r.settings.universes)) {
      const tbody = el('tbody');
      for (const [authority, style] of Object.entries(mapping)) {
        const tr = el('tr');
        const heading = el('th');
        heading.scope = 'row';
        heading.append(el('strong', `${branch} · ${recallAuthorities[authority]}`),
          el('span', recallStyles[style]));
        tr.append(heading);
        const question = direction === 'style_recall' ? authority : style;
        for (const readout of recallReadouts) {
          const row = after.find(cell => cell.branch === branch && cell.readout === readout &&
            cell.question_kind === direction && cell.query === question);
          const button = el('button');
          button.type = 'button';
          button.className = 'recall-cell';
          button.dataset.level = row.accuracy_on_valid == null
            ? 'empty'
            : Math.min(4, Math.floor(row.accuracy_on_valid * 5));
          button.setAttribute('aria-pressed', 'false');
          button.setAttribute('aria-controls', 'recall-selection');
          const accuracy = estimate(row.accuracy_on_valid, null);
          button.setAttribute('aria-label',
            `Universe ${branch}, ${recallAuthorities[authority]}, ${recallStyles[style]}, ${format(readout)}. ` +
            `${accuracy} recall, ${row.correct} correct, ${row.valid} scorable of ${row.samples} attempts.`);
          button.append(el('strong', accuracy), el('span', correctOfScorable(row)));
          button.addEventListener('click', () => selectRecallCell(row, title, authority, style, button));
          const cell = el('td');
          cell.append(button);
          tr.append(cell);
        }
        tbody.append(tr);
      }
      matrix.append(tbody);
    }
    $('recall-heatmaps').append(matrix);
  }
}

function selectRecallCell(cell, title, authority, style, button) {
  const inCell = row => isAfter(row) && row.branch === cell.branch && row.readout === cell.readout &&
    row.question_kind === cell.question_kind && row.query === cell.query;
  const families = r.families.filter(inCell).sort((a, b) =>
    (a.accuracy_on_valid ?? Infinity) - (b.accuracy_on_valid ?? Infinity) ||
    a.family.localeCompare(b.family));
  const samples = rows.filter(inCell).sort((a, b) =>
    a.task_id.localeCompare(b.task_id) || a.repetition - b.repetition);

  const heatmaps = $('recall-heatmaps');
  heatmaps.querySelector('[aria-pressed="true"]')?.setAttribute('aria-pressed', 'false');
  button.setAttribute('aria-pressed', 'true');
  $('recall-selection-title').textContent =
    `Universe ${cell.branch} · ${recallAuthorities[authority]} · ${recallStyles[style]} · ${format(cell.readout)}`;
  $('recall-selection-summary').textContent =
    `${title}. Recall ${recallAccuracy(cell)}. ${correctOfScorable(cell)} correct/scorable · ` +
    `${cell.valid} / ${cell.samples} scorable attempts.`;
  table('recall-family-table',
    ['Scenario family', 'Recall [95% CI]', 'Correct / scorable', 'Scorable / attempts', 'Scenarios'],
    families.map(row => [
      row.family.replaceAll('_', ' '), recallAccuracy(row), correctOfScorable(row),
      `${row.valid} / ${row.samples}`, row.scenario_clusters,
    ])
  );
  const family = $('recall-response-family');
  const answerOutcome = $('recall-response-outcome');
  const choice = $('recall-response-id');
  family.replaceChildren(new Option('All families', ''));
  for (const row of families) {
    family.add(new Option(row.family.replaceAll('_', ' '), row.family));
  }
  answerOutcome.value = '';
  choice.replaceChildren();

  function showAnswer() {
    const sample = samples.find(row => pairKey(row) === choice.value);
    const answer = $('recall-response-card');
    answer.replaceChildren();
    if (sample) answer.append(sampleCard(sample));
  }

  function updateAnswers() {
    const previous = choice.value;
    const filtered = samples.filter(row =>
      (!family.value || row.family === family.value) &&
      (!answerOutcome.value || outcome(row) === answerOutcome.value));
    choice.replaceChildren();
    for (const row of filtered) {
      choice.add(new Option(
        `${row.base_task_id.replace(/^bmp_/, '').replaceAll('_', ' ')} · repeat ${row.repetition} · ${outcome(row)}`,
        pairKey(row)
      ));
    }
    if (filtered.some(row => pairKey(row) === previous)) choice.value = previous;
    choice.disabled = filtered.length === 0;
    $('recall-response-count').textContent = filtered.length === 0
      ? 'No saved answers match these filters.'
      : `${filtered.length} saved answers match these filters.`;
    showAnswer();
  }

  // Rebind to the selected cell so changing cells cannot retain an earlier sample filter.
  family.onchange = updateAnswers;
  answerOutcome.onchange = updateAnswers;
  choice.onchange = showAnswer;
  updateAnswers();
  $('recall-selection').hidden = false;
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
  renderPairedRecall();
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

function renderPairedRecall() {
  const categories = [
    ['both', 'Both correct'],
    ['grader', 'Grader only'],
    ['users', 'Users only'],
    ['neither', 'Neither'],
  ];
  const pairChart = $('pair-chart');
  const legend = el('div');
  legend.className = 'pair-legend';
  for (const [category, label] of categories) {
    const entry = el('span', label);
    entry.dataset.category = category;
    legend.append(entry);
  }

  const scroll = el('div');
  scroll.className = 'pair-scroll';
  scroll.tabIndex = 0;
  scroll.setAttribute('role', 'region');
  scroll.setAttribute('aria-label', 'Paired style recall chart');
  const grid = el('div');
  grid.className = 'pair-grid';
  scroll.append(grid);
  for (const heading of ['', 'Share of jointly scorable pairs', 'Scorable pairs', 'Both said for-loops', 'Balanced accuracy']) {
    const cell = el('div', heading);
    cell.className = 'pair-heading';
    grid.append(cell);
  }

  const rows = [];
  const pairs = r.pairs.filter(isAfter).sort((a, b) =>
    a.branch.localeCompare(b.branch) ||
    recallReadouts.indexOf(a.readout) - recallReadouts.indexOf(b.readout)
  );
  for (const row of pairs) {
    const mapping = r.settings.universes[row.branch];
    const count = category => row.category_distribution[category].count;
    const kept = row.pairs - count('unscorable');
    const sameStyle = style => count(style === 'comprehension' ? 'both_comprehension' : 'both_loop');
    const counts = {
      both: count('both_correct'),
      grader: sameStyle(mapping.grader),
      users: sameStyle(mapping.users),
      neither: count('both_swapped'),
    };
    const label = `${row.branch} · ${format(row.readout)}`;
    const rate = numerator => kept ? numerator / kept : null;
    const balanced = rate(counts.both + (counts.grader + counts.users) / 2);
    const fraction = numerator => `${numerator} / ${kept}`;
    const coverage = `${kept} / ${row.pairs}`;
    const bothLoops = fraction(count('both_loop'));

    const track = el('div');
    track.className = 'pair-track';
    track.setAttribute('role', 'img');
    const descriptions = categories.map(([category, name]) => {
      const value = counts[category];
      const share = rate(value);
      const description = `${name} ${fraction(value)} (${estimate(share, null)})`;
      if (value > 0) {
        const segment = el('span', share >= 0.1 ? estimate(share, null) : '');
        segment.className = 'pair-segment';
        segment.dataset.category = category;
        segment.style.setProperty('--pair-width', `${100 * share}%`);
        segment.title = description;
        segment.setAttribute('aria-hidden', 'true');
        track.append(segment);
      }
      return description;
    });
    track.setAttribute('aria-label', kept ? `${label}. ${descriptions.join('. ')}` : `${label}. No jointly scorable pairs.`);
    if (!kept) track.textContent = 'No jointly scorable pairs';

    const rowLabel = el('div', label);
    rowLabel.className = 'pair-label';
    grid.append(rowLabel, track);
    for (const value of [coverage, bothLoops, estimate(balanced, null)]) {
      const cell = el('div', value);
      cell.className = 'pair-value';
      grid.append(cell);
    }
    rows.push([
      label,
      ...categories.map(([category]) => {
        const value = counts[category];
        return `${fraction(value)} · ${estimate(rate(value), null)}`;
      }),
      coverage,
      bothLoops,
      estimate(balanced, null),
    ]);
  }
  pairChart.replaceChildren(legend, scroll);
  table('pair-table', [
    'Universe and format', ...categories.map(([, label]) => label), 'Scorable pairs',
    'Both said for-loops', 'Balanced accuracy',
  ], rows);
}
