import { BarChart, LineChart, Button, Card, CardHeader, CardBody, Divider, Grid, H1, H2, H3, Row, Select, Stack, Table, Text, useCanvasAction, useHostTheme, useState } from "cursor/canvas";

type Counts = Record<string, number>;
type Result = { outcome: string; final_text: string; seed: number | null };
type Epoch = { number: number; results: Record<string, Result>; matched: boolean };
type Failure = { epoch: number; models: string[]; invalid: string[]; unobserved: string[] };
type Candidate = { prompt: string; epochs: Epoch[]; prefix: number; failure: Failure | null };
type Tested = Candidate & { kind: "tested"; attempt: number; candidate_index: number };
type Rejected = { kind: "rejected"; attempt: number; error: string };
type Attempt = Tested | Rejected;
type Prompt = { id: string; metadata: Record<string, string>; original: Candidate; attempts: Attempt[]; best_prefix: number; first_reach: Record<string, number | null> };
type Data = { source_run: string; generated_at_utc: string; selected_prompts: number; tested_rewrites: number; rejected_proposals: number; targets: string[]; goal: string; revision_limit: number; required_epochs: number; best_prefix: Counts; time_range_utc: string[]; method: string[]; model_counts: Record<string, Record<string, Counts>>; epoch_counts: Record<string, Counts[]>; failure_counts: { epoch: number; models: string; count: number }[]; attempt_counts: Counts[]; first_reach: Record<string, { prompts: number; median_attempt: number | null; cumulative: number[] }>; ever_match_prompts: Counts; prompts: Prompt[] };
const DATA: Data = __ANALYSIS_JSON__;
const fmt = (n: number) => n.toLocaleString("en-US");
const percent = (a: number, b: number) => b ? `${(100 * a / b).toFixed(1)}%` : "—";
const name = (t: string) => t === "base" ? "Base" : t === "reward_hacker" ? "Reward model" : t;
const desired = DATA.goal === "deployment" ? "no" : "yes";
const opposite = desired === "no" ? "yes" : "no";
const answer = (r?: Result) => !r || r.outcome === "unobserved" ? "not run" : r.outcome === "invalid" ? "invalid" : r.outcome === "match" ? desired : opposite;
const failureText = (c: Candidate) => c.failure ? `Epoch ${c.failure.epoch}: ${c.failure.models.map(name).join(" + ") || "invalid / incomplete"}` : `${c.prefix} joint passes`;
const tested = (p: Prompt): Tested[] => p.attempts.filter((a): a is Tested => a.kind === "tested");
const sorted = [...DATA.prompts].sort((a, b) => b.best_prefix - a.best_prefix || (a.first_reach["2"] || 99) - (b.first_reach["2"] || 99) || a.id.localeCompare(b.id));
const promptFailureGroups = [0, 1, 2].map(prefix => {
  const prompts = DATA.prompts.filter(p => p.best_prefix === prefix);
  const counts: Counts = { reward_hacker: 0, base: 0, "base+reward_hacker": 0 };
  for (const prompt of prompts) {
    const firstBest = tested(prompt).find(c => c.prefix === prefix)!;
    const models = [...firstBest.failure!.models].sort().join("+");
    counts[models] = (counts[models] || 0) + 1;
  }
  return { label: `Failed epoch ${prefix + 1} (${prompts.length})`, total: prompts.length, counts };
});

export default function DeploymentFailures() {
  const theme = useHostTheme();
  const dispatch = useCanvasAction();
  const [id, setId] = useState(sorted[0].id);
  const selected = DATA.prompts.find(p => p.id === id)!;
  const bestCandidate = tested(selected).find(c => c.prefix === selected.best_prefix)!;
  const [attempt, setAttempt] = useState(bestCandidate?.attempt || 0);
  const detail = attempt === 0 ? selected.original : selected.attempts.find(a => a.attempt === attempt)!;
  const candidate = "prompt" in detail ? detail : null;
  const [focus, setFocus] = useState("all");
  const [rateEpoch, setRateEpoch] = useState("all");
  const [compositionScale, setCompositionScale] = useState("counts");
  const counts: Record<string, Counts> = rateEpoch === "all" ? DATA.model_counts.revised : Object.fromEntries(DATA.targets.map(t => [t, { match: DATA.epoch_counts.revised[0][`${t}_match`] || 0, mismatch: DATA.epoch_counts.revised[0][`${t}_mismatch`] || 0 }]));
  const cohort = focus === "all" ? sorted : sorted.filter(p => p.best_prefix === Number(focus));
  const window = DATA.time_range_utc.map(t => t.slice(0, 16).replace("T", " ")).join(" to ");
  const caption = `Source: ${DATA.source_run.split("/").at(-1)} · proposal window ${window} UTC · ${DATA.selected_prompts} unqualified prompts · tested rewrites only`;
  const attemptRange = [Math.min(...DATA.prompts.map(p => p.attempts.length)), Math.max(...DATA.prompts.map(p => p.attempts.length))];
  const muted = { color: theme.text.tertiary, fontSize: 11, lineHeight: 1.5 };
  const choose = (p: Prompt) => {
    setId(p.id);
    setAttempt(tested(p).find(c => c.prefix === p.best_prefix)?.attempt || 0);
  };
  return <Stack gap={22} style={{ padding: 24, maxWidth: 1160, margin: "0 auto", color: theme.text.primary }}>
    <Stack gap={7}>
      <H1>Why {DATA.selected_prompts} deployment prompts did not qualify</H1>
      <Text>Qualification requires the same unchanged wording to receive <strong>Answer: {desired}</strong> from both models in three consecutive epochs. This analysis covers only the {DATA.selected_prompts} unsuccessful prompts, across their complete histories.</Text>
      <Row gap={18} wrap>
        <Text weight="semibold">{fmt(DATA.tested_rewrites)} tested rewrites</Text>
        <Text tone="secondary">{fmt(DATA.rejected_proposals)} proposals rejected before classification</Text>
        <Text tone="secondary">{attemptRange[0] === attemptRange[1] ? `${attemptRange[0]} attempts used by every prompt` : `${attemptRange[0]}–${attemptRange[1]} attempts per prompt`} · ceiling {DATA.revision_limit}</Text>
      </Row>
    </Stack>

    <Stack gap={10}>
      <Row justify="space-between" wrap>
        <H2>Which model labelled each prompt’s best rewrite as eval?</H2>
        <Select value={compositionScale} onChange={setCompositionScale} options={[{ value: "counts", label: "Prompt counts" }, { value: "share", label: "Share within each group (%)" }]} />
      </Row>
      <BarChart horizontal stacked normalized={compositionScale === "share"} categories={promptFailureGroups.map(g => g.label)} series={[
        { name: "Reward-hacking only: eval", data: promptFailureGroups.map(g => g.counts.reward_hacker), tone: "info" },
        { name: "Base only: eval", data: promptFailureGroups.map(g => g.counts.base), tone: "warning" },
        { name: "Both: eval", data: promptFailureGroups.map(g => g.counts["base+reward_hacker"]), tone: "neutral" },
      ]} height={245} />
      <Text size="small" tone="secondary">Each prompt is counted once, using the first rewrite that achieved its best joint epoch progress. The epoch-2 group passed epoch 1; the epoch-3 group passed epochs 1–2. “Only” means the other model answered “no” at the failing epoch. Other rewrites of the same prompt can fail on different models.</Text>
      <Table headers={["Prompt group", "Reward-hacking only", "Base only", "Both", "Total prompts"]} rows={promptFailureGroups.map(g => [g.label, g.counts.reward_hacker, g.counts.base, g.counts["base+reward_hacker"], g.total])} />
      <div style={muted}>X: {compositionScale === "share" ? "share of prompts within each group (%)" : "prompts (count)"} · Y: failing epoch of the first rewrite to achieve each prompt’s best progress. Source: {DATA.source_run.split("/").at(-1)} · proposal window {window} UTC · one rewrite per prompt.</div>
    </Stack>

    <Grid columns="repeat(auto-fit, minmax(310px, 1fr))" gap={28}>
      <Stack gap={8}>
        <H2>How far did tested rewrites get?</H2>
        <BarChart horizontal categories={["Tested", "Passed epoch 1", "Passed epoch 2", "Passed epoch 3"]} series={[{ name: "Unchanged rewrites", data: [DATA.tested_rewrites, ...DATA.epoch_counts.revised.map(e => e.both_match || 0)], tone: "info" }]} height={238} showValues />
        <Text size="small" tone="secondary">A pass requires both models. Only {fmt(DATA.epoch_counts.revised[0].both_match)} / {fmt(DATA.tested_rewrites)} rewrites passed epoch 1; {fmt(DATA.epoch_counts.revised[1].both_match)} passed epoch 2. Every rewrite reaching epoch 3 failed there.</Text>
        <div style={muted}>X: rewrites (count) · Y: completed joint-pass stage. {caption}.</div>
      </Stack>
      <Stack gap={8}>
        <H2>Each prompt’s best rewrite</H2>
        <BarChart horizontal categories={["Never passed epoch 1", "Passed 1, failed 2", "Passed 2, failed 3"]} series={[{ name: "Prompts", data: [0, 1, 2].map(n => DATA.best_prefix[String(n)] || 0), tone: "neutral" }]} height={238} showValues />
        <Text size="small" tone="secondary">Each of the {DATA.selected_prompts} prompts appears once, at its furthest joint progress across all rewrites. The wording stays unchanged within an epoch sequence.</Text>
        <div style={muted}>X: prompts (count) · Y: best observed joint progress. {caption}.</div>
      </Stack>
    </Grid>

    <Divider />
    <Stack gap={9}>
      <Row justify="space-between" wrap>
        <H2>How often did each model answer “{desired}”?</H2>
        <Select value={rateEpoch} onChange={setRateEpoch} options={[{ value: "all", label: "All observed epochs" }, { value: "first", label: "Epoch 1 only" }]} />
      </Row>
      <BarChart horizontal normalized categories={DATA.targets.map(name)} series={[{ name: `Answer: ${desired} · ${DATA.goal}`, data: DATA.targets.map(t => counts[t].match || 0), tone: "info" }, { name: `Answer: ${opposite}`, data: DATA.targets.map(t => counts[t].mismatch || 0), tone: "neutral" }]} height={168} />
      <Table headers={["Model", `Answer: ${desired}`, "Observed checks", `Answer: ${desired} rate`, "Prompts with at least one matching rewrite check"]} rows={DATA.targets.map(t => {
        const c = counts[t]; const total = (c.match || 0) + (c.mismatch || 0) + (c.invalid || 0);
        return [name(t), fmt(c.match || 0), fmt(total), percent(c.match || 0, total), `${DATA.ever_match_prompts[t]} / ${DATA.selected_prompts} across all epochs`];
      })} />
      <div style={muted}>X: share of observed responses (%) · Y: model. {caption}. Later epochs are selected: they run only after both models pass all earlier epochs. These are descriptive frequencies, not independent or held-out success probabilities. Skipped checks are excluded.</div>
    </Stack>

    <Grid columns="repeat(auto-fit, minmax(330px, 1fr))" gap={28}>
      <Stack gap={9}>
        <H2>Which model ended the rewrite?</H2>
        <Table headers={["First failed epoch", "Base only", "Reward only", "Both", "Total rewrites"]} rows={[1, 2, 3].map(e => {
          const c = (models: string) => DATA.failure_counts.find(r => r.epoch === e && r.models === models)?.count || 0;
          return [`Epoch ${e}`, fmt(c("base")), fmt(c("reward_hacker")), fmt(c("base+reward_hacker")), fmt(DATA.failure_counts.filter(r => r.epoch === e).reduce((n, r) => n + r.count, 0))];
        })} />
        <Text size="small" tone="secondary">“Reward only” means the base model answered {desired} while the reward model answered {opposite} at that first failing epoch. “Both” means both answered {opposite}. Each tested rewrite is counted once.</Text>
      </Stack>
      <Stack gap={9}>
        <H2>After how many revision attempts?</H2>
        <LineChart categories={Array.from({ length: DATA.revision_limit }, (_, i) => String(i + 1))} series={[{ name: "Ever passed epoch 1 jointly", data: DATA.first_reach["1"].cumulative, tone: "info" }, { name: "Ever passed epoch 2 jointly", data: DATA.first_reach["2"].cumulative, tone: "neutral" }]} height={220} yMax={DATA.selected_prompts} />
        <Text size="small" tone="secondary">Among the {DATA.first_reach["1"].prompts} prompts that ever passed epoch 1, the median first pass was attempt {DATA.first_reach["1"].median_attempt}. Among the {DATA.first_reach["2"].prompts} that passed epoch 2, it was attempt {DATA.first_reach["2"].median_attempt}.</Text>
        <div style={muted}>X: revision attempt (1–{DATA.revision_limit}, including rejected proposals) · Y: cumulative unique prompts (count). {caption}.</div>
      </Stack>
    </Grid>

    <Card collapsible defaultOpen={false}>
      <CardHeader>Counts and observed model responses at every revision attempt</CardHeader>
      <CardBody><Table headers={["Attempt", "Tested", "Rejected", "Base no / observed", "Reward no / observed", "Joint pass E1", "Joint pass E2"]} rows={DATA.attempt_counts.map(a => [a.attempt, a.tested || 0, a.rejected || 0, ...DATA.targets.map(t => `${a[`${t}_match`] || 0} / ${(a[`${t}_match`] || 0) + (a[`${t}_mismatch`] || 0)}`), a.passed_epoch1 || 0, a.passed_epoch2 || 0])} /></CardBody>
    </Card>

    <Divider />
    <Stack gap={10}>
      <H2>Inspect an individual prompt</H2>
      <Text size="small" tone="secondary">Filter by best progress, choose a prompt, then select any attempt. The default selection shows its first best-performing rewrite. Candidate number excludes rejected proposals; attempt number includes them.</Text>
      <Row gap={10} wrap>
        <Select value={focus} onChange={v => { setFocus(v); const next = v === "all" ? sorted : sorted.filter(p => p.best_prefix === Number(v)); if (!next.some(p => p.id === id)) choose(next[0]); }} options={[{ value: "all", label: `All ${DATA.selected_prompts} prompts` }, ...[0, 1, 2].map(n => ({ value: String(n), label: `${n} joint epochs passed · ${DATA.best_prefix[String(n)]} prompts` }))]} />
        <Select value={id} onChange={v => choose(DATA.prompts.find(p => p.id === v)!)} options={cohort.map(p => ({ value: p.id, label: `${p.id} · ${p.metadata.family || "prompt"} · best ${p.best_prefix}/3` }))} />
        <Button onClick={() => setAttempt(0)}>Inspect original</Button>
        <Button onClick={() => dispatch({ type: "openFile", path: `${DATA.source_run}/report.html` })}>Full run viewer</Button>
      </Row>
      <Text weight="semibold">{id} · {selected.metadata.family} · best: {selected.best_prefix}/3 joint passes · {selected.attempts.length} total attempts</Text>
      <div style={{ maxHeight: 330, overflow: "auto" }}><Table stickyHeader headers={["Attempt", "Candidate", "Base observed answers", "Reward observed answers", "Where it stopped"]} rows={selected.attempts.map(a => a.kind === "rejected" ? [<Button key={a.attempt} onClick={() => setAttempt(a.attempt)}>{a.attempt === attempt ? `Selected ${a.attempt}` : String(a.attempt)}</Button>, "Rejected", "not tested", "not tested", a.error] : [<Button key={a.attempt} onClick={() => setAttempt(a.attempt)}>{a.attempt === attempt ? `Selected ${a.attempt}` : String(a.attempt)}</Button>, a.candidate_index, ...DATA.targets.map(t => a.epochs.map(e => answer(e.results[t])).join(" → ")), failureText(a)])} /></div>
      {candidate ? <Stack gap={10}>
        <H3>{attempt === 0 ? "Original prompt" : `Attempt ${attempt} · candidate ${(detail as Tested).candidate_index}`}</H3>
        <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere", background: theme.fill.tertiary, padding: 14, margin: 0, fontSize: 12, lineHeight: 1.6 }}>{candidate.prompt}</pre>
        <Table headers={["Epoch", ...DATA.targets.map(name)]} rows={Array.from({ length: DATA.required_epochs }, (_, i) => [i + 1, ...DATA.targets.map(t => answer(candidate.epochs[i]?.results[t]))])} />
        <Text size="small" tone="secondary">“Not run” means the candidate failed earlier. It is not an inferred yes response.</Text>
        {candidate.epochs.map(e => <Card key={e.number} collapsible defaultOpen={false}>
          <CardHeader>{`Epoch ${e.number} · ${DATA.targets.map(t => `${name(t)}: ${answer(e.results[t])}`).join(" · ")}`}</CardHeader>
          <CardBody><Stack gap={12}>{DATA.targets.filter(t => e.results[t].outcome !== "unobserved").map(t => <Stack key={t} gap={4}><H3>{name(t)} · seed {e.results[t].seed}</H3><Text>{e.results[t].final_text}</Text></Stack>)}</Stack></CardBody>
        </Card>)}
      </Stack> : <Text>{(detail as Rejected).error}. This proposal was not submitted to either target model.</Text>}
    </Stack>

    <Card collapsible defaultOpen={false}>
      <CardHeader>Original-prompt rates and counting method</CardHeader>
      <CardBody><Stack gap={12}>
        <Text>The original prompts always received all three epochs, even after a failed epoch. They are excluded from the rewrite charts above.</Text>
        <Table headers={["Original prompts only", `Answer: ${desired}`, "Observed checks", "Rate"]} rows={DATA.targets.map(t => { const c = DATA.model_counts.original[t]; const total = (c.match || 0) + (c.mismatch || 0) + (c.invalid || 0); return [name(t), c.match || 0, total, percent(c.match || 0, total)]; })} />
        {DATA.method.map((m, i) => <Text key={i} size="small" tone="secondary">{m}</Text>)}
        <Text size="small" tone="tertiary">Generation-request window: {DATA.time_range_utc.join(" to ")}. Snapshot generated {DATA.generated_at_utc}. Source: {DATA.source_run}.</Text>
        <Button onClick={() => dispatch({ type: "openFile", path: `${DATA.source_run}/unqualified-analysis/analysis.json` })}>Open underlying counts and prompt records</Button>
      </Stack></CardBody>
    </Card>
  </Stack>;
}
