// Verify score distributions, bounds, and the generated model-specific viewer.
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
const [file,sdkModules,tscBinary]=process.argv.slice(2);
const temporary=fs.mkdtempSync(path.join(os.tmpdir(),'refinement-score-canvas-'));
process.on('exit',()=>fs.rmSync(temporary,{recursive:true,force:true}));
const config=path.join(temporary,'tsconfig.json');
fs.writeFileSync(config,JSON.stringify({files:[path.resolve(file)],compilerOptions:{
  target:'ES2022',module:'Node16',moduleResolution:'Node16',jsx:'react-jsx',strict:true,skipLibCheck:true,
  rootDir:path.dirname(path.resolve(file)),outDir:path.join(temporary,'out'),
  paths:{'cursor/canvas':[path.join(sdkModules,'cursor/canvas/index.d.ts')],react:[path.join(sdkModules,'@types/react/index.d.ts')],'react/*':[path.join(sdkModules,'@types/react/*')]},
  typeRoots:[path.join(sdkModules,'@types')],
}}));
const check=spawnSync(tscBinary,['--project',config],{encoding:'utf8'});
if(check.status!==0){console.error(check.stdout,check.stderr);process.exit(1);}
console.log('Canvas TypeScript check: no errors.');
const source=fs.readFileSync(file,'utf8');
const data=vm.runInNewContext(source.match(/const DATA: Data = (.*);\n/)[1]);
let states=[],slot=0;const actions=[];
const sdk={
  useState(initial){const i=slot++;if(!(i in states))states[i]=initial;return [states[i],value=>{states[i]=value;}];},
  useHostTheme(){return {text:{primary:'primary',tertiary:'tertiary'},fill:{tertiary:'surface'}};},
  useCanvasAction(){return action=>actions.push(action);},
};
for(const type of ['BarChart','Button','Card','CardBody','CardHeader','Divider','Grid','H1','H2','H3','Row','Select','Stack','Table','Text'])sdk[type]=props=>({type,props});
const jsx=(type,props)=>typeof type==='function'?type(props):({type,props});
const module={exports:{}};
vm.runInNewContext(fs.readFileSync(path.join(temporary,'out',path.basename(file).replace(/\.tsx$/,'.js')),'utf8'),{
  module,exports:module.exports,require(name){
    if(name==='cursor/canvas')return sdk;
    if(name==='react/jsx-runtime')return {jsx,jsxs:jsx};
    throw new Error(`Unexpected import: ${name}`);
  },
});
const render=()=>{slot=0;return module.exports.default();};
const walk=n=>n&&typeof n==='object'?[n,...[n.props?.children,n.props?.rows].flat(Infinity).flatMap(walk)]:[];
const ofType=(tree,type)=>walk(tree).filter(n=>n.type===type);
const text=n=>typeof n==='string'||typeof n==='number'?String(n):Array.isArray(n)?n.map(text).join(' '):n?text(n.props?.children):'';
const bars=tree=>ofType(tree,'BarChart');
let tree=render();
assert.equal(bars(tree).length,2);
const totals=chart=>Array.from(chart.props.series[0].data,(v,i)=>v+chart.props.series[1].data[i]);
assert.deepEqual(totals(bars(tree)[0]),[23,54,67,0]);
assert.deepEqual(totals(bars(tree)[1]),[7,33,77,27]);
assert.deepEqual(Array.from(bars(tree)[0].props.series[1].data),[0,54,67,0]);
assert.deepEqual(Array.from(bars(tree)[1].props.series[1].data),[0,24,48,0]);
assert.equal(bars(tree)[0].props.yMax,bars(tree)[1].props.yMax);
const units=tree=>ofType(tree,'Select').find(n=>n.props.options.some(o=>o.value==='percent'));
units(tree).props.onChange('percent');tree=render();
assert.ok(Math.abs(totals(bars(tree)[0]).reduce((a,b)=>a+b,0)-100)<1e-9);
units(tree).props.onChange('counts');tree=render();
const cohort=tree=>ofType(tree,'Select').find(n=>n.props.options.some(o=>o.value==='unqualified'));
cohort(tree).props.onChange('unqualified');tree=render();
assert.deepEqual(totals(bars(tree)[0]),[18,54,67,0]);
assert.deepEqual(totals(bars(tree)[1]),[2,33,77,27]);
cohort(tree).props.onChange('all');tree=render();
const chooser=tree=>ofType(tree,'Select').find(n=>n.props.options.some(o=>o.value.startsWith('spt_')));
for(const prompt of data.prompts){
  chooser(tree).props.onChange(prompt.id);tree=render();
  for(const target of Object.keys(data.targets)){
    const score=prompt.models[target];
    assert.ok(score.score_lower<=score.observed_score&&score.observed_score<=score.score_upper);
    assert.equal(score.observed_score,3-score.selected.no_prefix);
    assert.equal(score.selected.epochs.length,3);
  }
}
ofType(tree,'Button').find(n=>text(n)==='Open scores and source metadata').props.onClick();
assert.equal(actions.at(-1).path,`${data.output_directory}/scores.json`);
console.log('Canvas checks passed: both distributions, logical bounds, shared axes, percentages, 139-only cohort, and all 144 task inspectors.');
