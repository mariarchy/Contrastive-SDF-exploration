// Check generated canvas types and exercise selectors without paid inference.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
const [file, sdkModules, tscBinary, mode] = process.argv.slice(2);
const temporary = fs.mkdtempSync(path.join(os.tmpdir(),'refinement-canvas-'));
process.on('exit',()=>fs.rmSync(temporary,{recursive:true,force:true}));
const options = {
  target: 'ES2022', module: 'Node16', moduleResolution: 'Node16', jsx: 'react-jsx',
  strict: true, skipLibCheck: true,
  rootDir: path.dirname(path.resolve(file)),outDir:path.join(temporary,'out'),
  paths: {
    'cursor/canvas': [path.join(sdkModules, 'cursor/canvas/index.d.ts')],
    'react': [path.join(sdkModules, '@types/react/index.d.ts')],
    'react/*': [path.join(sdkModules, '@types/react/*')],
  },
  typeRoots: [path.join(sdkModules, '@types')],
};
const config=path.join(temporary,'tsconfig.json');
fs.writeFileSync(config,JSON.stringify({compilerOptions:options,files:[path.resolve(file)]}));
const check=spawnSync(tscBinary,['--project',config],{encoding:'utf8'});
if(check.status!==0){console.error(check.stdout,check.stderr);process.exit(1);}
console.log('Canvas TypeScript check: no errors.');
const source = fs.readFileSync(file, 'utf8');
const dataExpression = source.match(/const DATA:\s?Data = (.*);\n/)[1];
const data = vm.runInNewContext(dataExpression);
let states = [], slot = 0;
const actions = [];
const sdk = {
  useState(initial) { const i = slot++; if (!(i in states)) states[i] = initial; return [states[i], v => { states[i] = v; }]; },
  useHostTheme() { return {text:{primary:'primary',tertiary:'tertiary',link:'link'},fill:{tertiary:'surface'}}; },
  useCanvasAction() { return action => actions.push(action); },
};
for (const name of ['BarChart','LineChart','Button','Card','CardHeader','CardBody','Divider','Grid','H1','H2','H3','Row','Select','Stack','Table','Text']) {
  sdk[name] = props => ({type:name,props});
}
const jsx = (type,props) => typeof type === 'function' ? type(props) : ({type,props});
const module = {exports:{}};
const js = fs.readFileSync(path.join(temporary,'out',path.basename(file).replace(/\.tsx$/,'.js')),'utf8');
vm.runInNewContext(js, {module,exports:module.exports,require(name){
  if(name==='cursor/canvas')return sdk;
  if(name==='react/jsx-runtime')return {jsx,jsxs:jsx};
  throw new Error(`Unexpected import: ${name}`);
}});
const render = () => { slot=0; return module.exports.default(); };
const walk = n => n && typeof n === 'object' ? [n,...[n.props?.children,n.props?.rows].flat(Infinity).flatMap(walk)] : [];
const ofType = (tree,type) => walk(tree).filter(n=>n.type===type);
const text = n => typeof n==='string'||typeof n==='number' ? String(n) : Array.isArray(n) ? n.map(text).join(' ') : n ? text(n.props?.children) : '';
let tree = render();
if(mode==='selection'){
  const thresholdSelect=t=>ofType(t,'Select').find(n=>n.props.options.some(o=>o.value==='3'));
  const policySelect=t=>ofType(t,'Select').find(n=>n.props.options.some(o=>o.value==='first'));
  const taskSelect=t=>ofType(t,'Select').find(n=>n.props.options.some(o=>o.value.startsWith('spt_')));
  const rules=ofType(tree,'Table').find(n=>n.props.headers[0]==='Retrospective rule');
  assert.deepEqual(Array.from(rules.props.rows,r=>r[1]),[101,32,5]);
  for(const k of ['1','2','3']){
    thresholdSelect(tree).props.onChange(k);tree=render();
    for(const policy of ['first','strongest','closest_length','strongest_then_closest']){
      policySelect(tree).props.onChange(policy);tree=render();
      const chart=ofType(tree,'BarChart').find(n=>n.props.categories[0]==='≤1.25×');
      assert.equal(chart.props.series[0].data.reduce((s,v)=>s+v,0),data.summaries.find(s=>s.threshold===Number(k)&&s.policy===policy).count);
    }
  }
  for(const task of data.prompts){taskSelect(tree).props.onChange(task.id);tree=render();assert.ok(text(tree).includes(task.id));}
  ofType(tree,'Button').find(n=>text(n)==='Open full prompt histories').props.onClick();
  assert.equal(actions.at(-1).path,`${data.source_run}/report.html`);
  assert.equal(data.length_bands.find(b=>b.threshold===2&&b.kind==='relative'&&b.cap===.25).count,2);
  console.log(`Selection canvas checks passed: all thresholds, policies, paired length distributions, all ${data.prompts.length} task inspectors, and source links.`);
  process.exit(0);
}
const composition = t => ofType(t,'BarChart').find(n=>n.props.series[0].name==='Reward-hacking only: eval');
assert.equal(composition(tree).props.stacked,true);
assert.equal(composition(tree).props.normalized,false);
assert.deepEqual(Array.from(composition(tree).props.series[0].data),[20,37,18]);
assert.deepEqual(Array.from(composition(tree).props.series[1].data),[3,5,1]);
assert.deepEqual(Array.from(composition(tree).props.series[2].data),[20,27,8]);
assert.deepEqual(Array.from(composition(tree).props.categories),['Failed epoch 1 (43)','Failed epoch 2 (69)','Failed epoch 3 (27)']);
const scaleSelect = t => ofType(t,'Select').find(n=>n.props.options.some(o=>o.value==='share'));
scaleSelect(tree).props.onChange('share');tree=render();
assert.equal(composition(tree).props.normalized,true);
scaleSelect(tree).props.onChange('counts');tree=render();
const rateTable = t => ofType(t,'Table').find(n=>n.props.headers[0]==='Model');
assert.equal(rateTable(tree).props.rows[0][2], '2,140');
ofType(tree,'Select').find(n=>n.props.options.some(o=>o.value==='first')).props.onChange('first');
tree=render(); assert.equal(rateTable(tree).props.rows[0][2], '1,925');
const focusSelect = t => ofType(t,'Select').find(n=>n.props.options.some(o=>o.value==='0'));
focusSelect(tree).props.onChange('0'); tree=render();
const promptSelect = t => ofType(t,'Select').find(n=>n.props.options.some(o=>o.value.startsWith('spt_')));
assert.equal(promptSelect(tree).props.options.length, data.best_prefix['0']);
focusSelect(tree).props.onChange('all');tree=render();
for (const prompt of data.prompts) {
  promptSelect(tree).props.onChange(prompt.id);tree=render();
  assert.ok(text(tree).includes(prompt.id));
  const matrix=ofType(tree,'Table').find(n=>n.props.headers[0]==='Epoch');
  assert.equal(matrix.props.rows.length,data.required_epochs);
}
const withRejected=data.prompts.find(p=>p.attempts.some(a=>a.kind==='rejected'));
promptSelect(tree).props.onChange(withRejected.id);tree=render();
const blocked=withRejected.attempts.find(a=>a.kind==='rejected');
ofType(tree,'Button').find(n=>text(n)===String(blocked.attempt)).props.onClick();tree=render();
assert.ok(text(tree).includes('not submitted to either target model'));
ofType(tree,'Button').find(n=>text(n)==='Inspect original').props.onClick();tree=render();
assert.ok(text(tree).includes('Original prompt'));
ofType(tree,'Button').find(n=>text(n)==='Full run viewer').props.onClick();
assert.equal(actions.at(-1).path,`${data.source_run}/report.html`);
assert.equal(data.tested_rewrites+data.rejected_proposals,data.selected_prompts*data.revision_limit);
assert.equal(data.failure_counts.reduce((s,r)=>s+r.count,0),data.tested_rewrites);
console.log(`Canvas interaction checks passed: rates, filters, all ${data.prompts.length} prompts, epoch matrices, rejected attempts, originals, and source link.`);
