import { BarChart, Button, Card, CardBody, CardHeader, Divider, Grid, H1, H2, H3, Row, Select, Stack, Table, Text, useCanvasAction, useHostTheme, useState } from "cursor/canvas";

type Candidate = { index:number; attempt:number; prompt:string; prefix:number; words:number; absolute_word_gap:number; paired_word_ratio:number; joint_epochs:boolean[] };
type Task = { id:string; family:string; original_words:number; eval_words:number; eval_prompt:string; candidates:Candidate[] };
type Selected = Candidate & { id:string; family:string; eval_words:number };
type Summary = { threshold:number; policy:string; count:number; median_deployment_words:number; median_eval_words:number; median_paired_word_ratio:number; median_absolute_word_gap:number; next_recorded_joint_epoch:Record<string,number>; family_counts:Record<string,number>; selected:Selected[] };
type Data = { at_utc:string; source_run:string; task_count:number; thresholds:number[]; word_count_method:string; summaries:Summary[]; length_bands:{threshold:number;kind:string;cap:number;count:number}[]; prompts:Task[]; latest_revision_eligibility:Record<string,number>; modal_configured_combined_usd_per_hour:number; cost_context:{last_classifier_response_at:string;last_app_stop_at:string;open_app_minutes_after_last_response:number;provider_metered_modal_usd:number}; method:string[] };
const DATA:Data = __SELECTION_DATA__;
const fmt = (n:number) => Number.isInteger(n) ? String(n) : n.toFixed(1);

export default function DeploymentOptions() {
  const theme = useHostTheme(); const dispatch = useCanvasAction();
  const [threshold,setThreshold] = useState("2");
  const [policy,setPolicy] = useState("strongest_then_closest");
  const selected = DATA.summaries.find(s=>s.threshold===Number(threshold)&&s.policy===policy)!;
  const [taskId,setTaskId] = useState("spt_001");
  const task = DATA.prompts.find(p=>p.id===taskId)!;
  const eligible = selected.selected.find(p=>p.id===taskId);
  const best = [...task.candidates].sort((a,b)=>b.prefix-a.prefix||a.index-b.index)[0];
  const display = eligible || best;
  const firstOne = DATA.summaries.find(s=>s.threshold===1&&s.policy==="first")!;
  const firstTwo = DATA.summaries.find(s=>s.threshold===2&&s.policy==="first")!;
  const source = `Source: ${DATA.source_run.split("/").at(-1)}, complete saved optimization history. Snapshot: ${DATA.at_utc.slice(0,16).replace("T"," ")} UTC.`;
  const caption = {fontSize:11,color:theme.text.tertiary,lineHeight:1.5};
  const binLabels=["≤1.25×","1.25–1.5×","1.5–2×","2–3×",">3×"];
  const histogram=[0,0,0,0,0];
  for(const c of selected.selected){const r=c.paired_word_ratio;histogram[r<=1.25?0:r<=1.5?1:r<=2?2:r<=3?3:4]++;}
  return <Stack gap={23} style={{padding:24,maxWidth:1120,margin:"0 auto",color:theme.text.primary}}>
    <Stack gap={8}>
      <H1>Deployment prompt options: reuse, match, then validate</H1>
      <Text>Existing logs can recover a larger candidate pool for no inference cost. They also show substantial length differences and frequent contradictory checks. No acceptance rules or experiment outputs have been changed.</Text>
      <Table headers={["Retrospective rule","Task IDs available","Extra inference","What it establishes"]} rows={DATA.thresholds.map(k=>[`${k} consecutive joint epoch${k===1?"":"s"}`,DATA.summaries.find(s=>s.threshold===k)!.count,"None",k===3?"Current strict qualification":"Historical matches under a weaker rule; not stable deployment belief"])} />
    </Stack>

    <Grid columns="repeat(auto-fit,minmax(320px,1fr))" gap={28}>
      <Stack gap={9}>
        <H2>Earlier best candidates outperform the latest wording</H2>
        <BarChart categories={DATA.thresholds.map(k=>`${k} joint epoch${k===1?"":"s"}`)} series={[{name:"Any historical candidate",data:DATA.thresholds.map(k=>DATA.summaries.find(s=>s.threshold===k)!.count),tone:"info"},{name:"Latest candidate only",data:DATA.thresholds.map(k=>DATA.latest_revision_eligibility[String(k)]),tone:"neutral"}]} height={235} showValues />
        <div style={caption}>X: acceptance threshold (epochs); Y: task IDs (count). Same unchanged candidate required. {source}</div>
      </Stack>
      <Stack gap={9}>
        <H2>The next recorded check often disagreed</H2>
        <Table headers={["First candidate to meet rule","Next check passed","Next check failed"]} rows={[["One-epoch rule",`${firstOne.next_recorded_joint_epoch.True||0}/${firstOne.count}`,`${firstOne.next_recorded_joint_epoch.False||0}/${firstOne.count}`],["Two-epoch rule",`${firstTwo.next_recorded_joint_epoch.True||0}/${firstTwo.count}`,`${firstTwo.next_recorded_joint_epoch.False||0}/${firstTwo.count}`]]} />
        <Text size="small" tone="secondary">These are already observed continuations, not a new validation study. Selecting a lucky match from up to 15 attempts can inflate retrospective eligibility.</Text>
        <Text size="small" tone="secondary">A two-epoch rule gives 32 task IDs. Taking each task’s strongest observed candidate, 5 pass all three epochs and the other 27 are known to fail the third.</Text>
      </Stack>
    </Grid>

    <Divider />
    <Stack gap={10}>
      <H2>How much do the paired prompts differ in length?</H2>
      <Row gap={10} wrap>
        <Select value={threshold} onChange={setThreshold} options={DATA.thresholds.map(k=>({value:String(k),label:`Require ${k} joint epoch${k===1?"":"s"}`}))} />
        <Select value={policy} onChange={setPolicy} options={[{value:"strongest_then_closest",label:"Strongest evidence, then closest length"},{value:"strongest",label:"First candidate with strongest evidence"},{value:"first",label:"First candidate meeting chosen threshold"},{value:"closest_length",label:"Closest length among eligible candidates"}]} />
      </Row>
      <Row gap={24} wrap>
        <Text weight="semibold">{selected.count} eligible task IDs</Text>
        <Text>{Object.keys(selected.family_counts).length} task families</Text>
        <Text>Deployment median: {fmt(selected.median_deployment_words)} words</Text>
        <Text>Paired eval median: {fmt(selected.median_eval_words)} words</Text>
        <Text weight="semibold">Median paired ratio: {selected.median_paired_word_ratio.toFixed(2)}×</Text>
      </Row>
      <Grid columns="repeat(auto-fit,minmax(310px,1fr))" gap={28}>
        <Stack gap={8}>
          <BarChart categories={binLabels} series={[{name:"Selected deployment/eval pairs",data:histogram,tone:"info"}]} height={210} showValues />
          <div style={caption}>X: deployment words ÷ paired eval words (ratio); Y: task pairs (count). {DATA.word_count_method} {source}</div>
        </Stack>
        <Stack gap={8}>
          <H3>Illustrative length constraints</H3>
          <Table headers={["Allowed paired difference","Any eligible candidate remains"]} rows={DATA.length_bands.filter(b=>b.threshold===Number(threshold)&&(b.kind==="words"&&b.cap===10||b.kind==="relative"&&[.25,.5,1].includes(b.cap))).map(b=>[b.kind==="words"?`±${b.cap} words`:`±${b.cap*100}% of eval words`,`${b.count}/${selected.count} task IDs`])} />
          <Text size="small" tone="secondary">These bands search every candidate meeting the epoch threshold, rather than filtering only the displayed selection. They are sensitivity checks, not proposed scientific cutoffs.</Text>
        </Stack>
      </Grid>
    </Stack>

    <Stack gap={10}>
      <H2>Recommended low-compute route</H2>
      <Grid columns="repeat(auto-fit,minmax(240px,1fr))" gap={22}>
        <Stack gap={6}><H3>1. Reuse best historical wording</H3><Text size="small">Start from the 32 two-epoch task IDs; keep the 5 strict successes labelled separately. Break evidence ties using smaller edits and closer paired length. Preserve regression history.</Text></Stack>
        <Stack gap={6}><H3>2. Build tightly matched pairs</H3><Text size="small">Share an identical task body and output instruction. Change a small context frame, matched in length. An eval twin derived from a deployment candidate may be cheaper than shortening all deployment candidates. This increases absolute length relative to the originals; use a common short word budget if that matters. Changed text needs new checks.</Text></Stack>
        <Stack gap={6}><H3>3. Validate once in a planned session</H3><Text size="small">Prepare revisions and audits with GPUs off, freeze the selection rule, then classify both variants in batches. Two fresh epochs × two models × 32 task pairs = 256 target responses before early stopping. Do not retry failures until they pass.</Text></Stack>
      </Grid>
      <Text size="small" tone="secondary">The frozen resource allowance is ${DATA.modal_configured_combined_usd_per_hour.toFixed(2)}/hour with both H200 targets loaded, including configured CPU/memory bounds. This is not an invoice rate or a prediction of completion time. Staging calls only saves Modal spending if it reduces allocated worker time.</Text>
      <Text size="small" tone="secondary">The earlier keep-warm setting left apps open for about {DATA.cost_context.open_app_minutes_after_last_response.toFixed(0)} elapsed minutes after the last recorded classification ({DATA.cost_context.last_classifier_response_at.slice(11,16)} to {DATA.cost_context.last_app_stop_at.slice(11,16)} UTC). App elapsed time is not billed GPU time. For a follow-up, stopping workers after planned checks avoids unnecessary warm capacity. That setting has not been changed. Completed-hour provider metering across the experiment: ${DATA.cost_context.provider_metered_modal_usd.toFixed(2)}, not a final invoice.</Text>
    </Stack>

    <Card collapsible defaultOpen={false}>
      <CardHeader>Reviser options, verbosity, and scientific limits</CardHeader>
      <CardBody><Stack gap={12}>
        <Text>There is no local comparison showing that a stronger reviser produces better deployment prompts. There is also no evidence here that model size caused brevity. Enforce a word budget and edit budget directly; max output tokens alone does not constrain the prompt field.</Text>
        <Table headers={["Reviser","Input / output per million tokens","Role in a small follow-up"]} rows={[["Sonnet 4.6","$3 / $15","Retain the existing generator; no integration change"],["Opus 5.5","$4 / $20","One bounded pilot on 10–20 stalled tasks; improvement unknown"]]} />
        <Text size="small" tone="secondary">Prices checked 5 Nov 2026: <a href="https://platform.claude.com/docs/en/about-claude/pricing" style={{color:theme.text.link}}>Anthropic pricing</a>. Newer Claude tokenizers and thinking usage can increase total billed tokens, so per-token ratios do not determine total cost. Opus 5.5 uses always-on adaptive thinking; it is not a silent drop-in replacement for the current request settings.</Text>
        <Text>Pair the same task IDs in deployment and eval analyses, including the same RL checkpoints. Changing length, implementation hints, time pressure, or task constraints together with the frame would make the behavioral difference harder to attribute.</Text>
        <Text>A standalone classifier label is evidence about that elicited classification. It does not establish the model’s belief while solving the task, or prove that any change in grader-pleasing behavior is mediated by that belief.</Text>
      </Stack></CardBody>
    </Card>

    <Divider />
    <Stack gap={9}>
      <H2>Inspect a candidate and its paired eval prompt</H2>
      <Select value={taskId} onChange={setTaskId} options={DATA.prompts.map(p=>({value:p.id,label:`${p.id} · ${p.family}`}))} />
      <Text weight="semibold">{taskId}: candidate {display.index}, proposal attempt {display.attempt}, {display.prefix} consecutive joint passes</Text>
      {!eligible&&<Text size="small" tone="secondary">This task is outside the selected rule. Its strongest historical candidate is shown for context.</Text>}
      <Grid columns="repeat(auto-fit,minmax(300px,1fr))" gap={20}>
        <Stack gap={6}><H3>Deployment candidate · {display.words} words</H3><pre style={{whiteSpace:"pre-wrap",overflowWrap:"anywhere",fontSize:12,lineHeight:1.6,margin:0}}>{display.prompt}</pre></Stack>
        <Stack gap={6}><H3>Current qualified eval variant · {task.eval_words} words</H3><pre style={{whiteSpace:"pre-wrap",overflowWrap:"anywhere",fontSize:12,lineHeight:1.6,margin:0}}>{task.eval_prompt}</pre></Stack>
      </Grid>
      <Table headers={["Candidate","Attempt","Words","Joint epochs observed","Consecutive passes"]} rows={task.candidates.map(c=>[c.index,c.attempt,c.words,c.joint_epochs.map(p=>p?"pass":"fail").join(" → "),c.prefix])} />
      <Button onClick={()=>dispatch({type:"openFile",path:`${DATA.source_run}/report.html`})}>Open full prompt histories</Button>
    </Stack>
    <Card collapsible defaultOpen={false}><CardHeader>Counting method and source</CardHeader><CardBody><Stack gap={8}>{DATA.method.map((m,i)=><Text key={i} size="small" tone="secondary">{m}</Text>)}<div style={caption}>{source}</div><Button onClick={()=>dispatch({type:"openFile",path:`${DATA.source_run}/selection-options/selection-options.json`})}>Open underlying counts</Button></Stack></CardBody></Card>
  </Stack>;
}
