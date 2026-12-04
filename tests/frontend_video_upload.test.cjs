const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../src/chokepoint/web/app.js'), 'utf8')
  .replace(/\ninitialize\(\);\s*$/, '\n');
const tick = () => new Promise(resolve => setImmediate(resolve));

function page() {
  const roots = new Map(), calls = [], fetches = [], listeners = new Map();
  function element() {
    const children = new Map(), attributes = new Map();
    return {value:'', textContent:'', innerHTML:'', hidden:false, disabled:false, checked:false,
      files:[], dataset:{}, firstChild:{textContent:''}, isConnected:true,
      classList:{toggle(){},add(){},remove(){}},
      addEventListener(name, callback) { listeners.set(`${this.id}:${name}`, callback); },
      querySelector(selector) {
        if (selector === '.empty-state') return null;
        if (!children.has(selector)) children.set(selector, element());
        return children.get(selector);
      }, querySelectorAll(){ return []; },
      setAttribute(name,value){attributes.set(name,value);}, getAttribute(name){return attributes.get(name);},
      removeAttribute(name){attributes.delete(name);}, append(){}, remove(){},
      close(){this.closed=true;},
    };
  }
  const get = selector => {
    if (!roots.has(selector)) { const node=element(); node.id=selector; roots.set(selector,node); }
    return roots.get(selector);
  };
  class FormData {
    constructor(){this.fields=new Map();}
    append(name,value){this.fields.set(name,value);}
    get(name){return this.fields.get(name) ?? null;}
  }
  const ctx = vm.createContext({console,FormData,AbortController,
    document:{hidden:false,querySelector:get,querySelectorAll(){return [];},createElement:element,addEventListener(){}},
    window:{addEventListener(){}},location:{hash:''},history:{replaceState(){}},
    setTimeout(){return 1;},clearTimeout(){},
    URL:{createObjectURL(){return 'blob:processed';},revokeObjectURL(){}},
    fetch:async url=>{fetches.push(url);return {ok:true,headers:{get(){return null;}},async blob(){return {};}};},
  });
  vm.runInContext(source,ctx);
  const run = code=>vm.runInContext(code,ctx);
  const form=get('#camera-form');
  form.elements={name:{value:' Recording '},location:{value:' Lab '},source_type:get('#camera-source-type'),source:get('#camera-source')};
  form.elements.source_type.value='video';
  get('#camera-video-mode').value='upload';
  get('#camera-enabled').checked=true;
  form.querySelectorAll=()=>[get('#camera-submit'),get('#camera-source-type'),get('#camera-video-file')];
  ctx.form=form;ctx.calls=calls;
  run('api=async(url,options={},timeout)=>{calls.push({url,options,timeout});return {id:"saved"};};refresh=async()=>{};toast=()=>{};');
  return {ctx,run,get,calls,fetches,listeners,form};
}

test('upload picker replaces path validation while local path and stream inputs still work',()=>{
  const p=page();p.run('updateSourceForm()');
  assert.equal(p.get('#camera-video-file').required,true);
  assert.equal(p.get('#camera-source').disabled,true);
  assert.equal(p.get('#camera-source-label').hidden,true);
  assert.match(p.get('#camera-source-help').textContent,/track bodies and faces.*locally/);
  p.get('#camera-video-mode').value='path';p.run('updateSourceForm()');
  assert.equal(p.get('#camera-source').required,true);
  assert.equal(p.get('#camera-source').disabled,false);
  assert.equal(p.get('#camera-video-file').disabled,true);
  p.get('#camera-source-type').value='rtsp';p.run('updateSourceForm()');
  assert.equal(p.get('#camera-video-options').hidden,true);
  assert.equal(p.get('#camera-source').required,true);
});

test('new recording sends multipart metadata and keeps a large upload pending without duplicate submissions',async()=>{
  const p=page();const file={name:'entrance.mp4',size:1024};p.get('#camera-video-file').files=[file];
  p.get('#roi-enabled').checked=true;
  for(const [key,value] of Object.entries({left:'0.1',top:'0.2',right:'0.8',bottom:'0.9'}))p.get(`#roi-${key}`).value=value;
  p.run('api=(url,options,timeout)=>{calls.push({url,options,timeout});return new Promise(resolve=>globalThis.finishSave=resolve);};');
  const pending=p.run('saveCamera({preventDefault(){},currentTarget:form})');
  await p.run('saveCamera({preventDefault(){},currentTarget:form})');
  assert.equal(p.calls.length,1);
  const request=p.calls[0];assert.equal(request.url,'/api/cameras/upload-video');assert.equal(request.timeout,600000);
  assert.equal(request.options.body.get('file'),file);
  assert.equal(request.options.body.get('name'),'Recording');
  assert.equal(request.options.body.get('enabled'),'true');
  assert.deepEqual(JSON.parse(request.options.body.get('roi')),[[.1,.2],[.8,.2],[.8,.9],[.1,.9]]);
  assert.equal(p.get('#camera-submit').disabled,true);
  assert.equal(p.get('#camera-upload-status').hidden,false);
  p.run('finishSave({id:"saved"})');await pending;
  assert.equal(p.get('#camera-dialog').closed,true);
  assert.equal(p.get('#camera-submit').disabled,false);
  assert.equal(p.get('#camera-upload-status').hidden,true);
});

test('editing a recording keeps its saved source without requiring another upload',async()=>{
  const p=page();p.run('app.editingCamera={id:"existing",source_type:"video",status:"stopped",source_masked:"clip.mp4",restricted_zones:[]};updateSourceForm();');
  assert.equal(p.get('#camera-video-file').required,false);
  assert.match(p.get('#camera-video-selected').textContent,/Saved video.*clip.mp4/);
  await p.run('saveCamera({preventDefault(){},currentTarget:form})');
  assert.equal(p.calls[0].url,'/api/cameras/existing');
  assert.equal(p.calls[0].options.method,'PUT');
  assert.equal(JSON.parse(p.calls[0].options.body).source,'');
});

test('replacement recording updates the same camera and preserves its zones',async()=>{
  const p=page();p.get('#camera-video-file').files=[{name:'replacement.avi',size:300}];
  p.run('app.editingCamera={id:"existing",source_type:"video",status:"stopped",restricted_zones:[{id:"zone"}]};');
  await p.run('saveCamera({preventDefault(){},currentTarget:form})');
  assert.equal(p.calls[0].options.body.get('camera_id'),'existing');
  assert.deepEqual(JSON.parse(p.calls[0].options.body.get('restricted_zones')),[{id:'zone'}]);
});

test('switching to a local path ignores a previously selected upload file',async()=>{
  const p=page();p.get('#camera-video-file').files=[{name:'unused.mp4',size:300}];
  p.get('#camera-video-mode').value='path';p.get('#camera-source').value='C:\\Videos\\clip.mp4';
  await p.run('saveCamera({preventDefault(){},currentTarget:form})');
  assert.equal(p.calls[0].url,'/api/cameras');
  assert.equal(JSON.parse(p.calls[0].options.body).source,'C:\\Videos\\clip.mp4');
});

test('invalid, empty and oversized uploads fail visibly and release the save button for retry',async()=>{
  const p=page();
  for(const file of [null,{name:'empty.mp4',size:0},{name:'huge.mp4',size:2*1024**3+1}]){
    p.get('#camera-video-file').files=file?[file]:[];
    await p.run('saveCamera({preventDefault(){},currentTarget:form})');
    assert.equal(p.calls.length,0);assert.equal(p.get('#camera-error').hidden,false);assert.equal(p.get('#camera-submit').disabled,false);
  }
  const file={name:'invalid.mp4',size:100};p.get('#camera-video-file').files=[file];
  p.run('api=async()=>{throw new Error("Cannot decode this video.");};');
  await p.run('saveCamera({preventDefault(){},currentTarget:form})');
  assert.match(p.get('#camera-error').textContent,/Cannot decode/);
  assert.equal(p.get('#camera-dialog').closed,undefined);
  assert.equal(p.get('#camera-video-file').files[0],file);
  assert.equal(p.get('#camera-submit').disabled,false);
});

test('finished recordings keep the final frame, offer Replay and stop fetching after one final preview',async()=>{
  const p=page();p.run('app.connected=true;app.view="cameras";app.state.cameras=[{id:"clip",name:"Recording",source_type:"video",status:"ended",frames:12,stream_epoch:1}];renderCameraGrids();globalThis.card=gridMaps.get("camera-grid").get("clip");');
  const card=p.run('card'),image=card.querySelector('img');
  assert.equal(card.dataset.previewActive,'true');
  assert.match(card.querySelector('.camera-toggle').innerHTML,/Replay/);
  assert.match(card.querySelector('.preview-fps').textContent,/12 frames processed/);
  p.get('#camera-grid').querySelectorAll=()=>[card];
  p.run('refreshPreviews()');await tick();
  assert.equal(p.fetches.length,1);
  p.ctx.image=image;p.run('finishPreview(card,image);renderCameraGrids();refreshPreviews();');
  assert.equal(image.hidden,false);
  assert.equal(card.querySelector('.preview-empty').hidden,true);
  assert.equal(card._finishedPreviewFetched,true);
  assert.equal(p.fetches.length,1);
  p.run('app.state.cameras[0].status="starting";app.state.cameras[0].stream_epoch=2;renderCameraGrids();');
  assert.equal(card._finishedPreviewFetched,false);
  assert.equal(image.hidden,true);
});
