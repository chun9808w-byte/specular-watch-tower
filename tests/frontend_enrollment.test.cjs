const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../src/chokepoint/web/app.js'), 'utf8')
  .replace(/\ninitialize\(\);\s*$/, '\n');

function page() {
  const elements = new Map(), requests = [], serverPeople = [], revoked = [];
  const get = selector => {
    if (!elements.has(selector)) elements.set(selector, {
      value:'', checked:false, hidden:false, disabled:false, dataset:{}, innerHTML:'', textContent:'', open:false,
      classList:{toggle(){},add(){},remove(){}}, addEventListener(){}, querySelectorAll(){return [];},
      reset(){}, close(){this.open=false;},
    });
    return elements.get(selector);
  };
  class FormData {
    constructor(){this.fields = new Map();}
    append(key,value){if(!this.fields.has(key))this.fields.set(key,[]);this.fields.get(key).push(value);}
    get(key){return this.fields.get(key)?.[0] ?? null;}
    getAll(key){return this.fields.get(key) || [];}
  }
  const context = vm.createContext({console,FormData,requests,serverPeople,
    document:{querySelector:get,querySelectorAll(){return [];},addEventListener(){}},
    window:{addEventListener(){}},location:{hash:''},history:{replaceState(){}},
    URL:{revokeObjectURL(url){revoked.push(url);}},setTimeout(){},clearTimeout(){},
  });
  vm.runInContext(source,context);
  const run = code => vm.runInContext(code,context);
  run(`openDialog=id=>{$(id).open=true;};toast=()=>{};
    refresh=async()=>{app.people=serverPeople.slice();};
    api=async(url,options)=>{
      const data=options.body,identity=data.get('identity'),profile=JSON.parse(data.get('profile'));
      requests.push({url,identity,profile,updateExisting:data.get('update_existing'),files:data.getAll('files')});
      const old=serverPeople.find(person=>person.identity===identity);
      if(old && data.get('update_existing')!=='true')throw Error('ID already registered');
      if(old)Object.assign(old,profile);else serverPeople.push({identity,...profile,samples:3});
      return {identity,accepted:3,skipped:0};
    };`);
  get('#enroll-form').querySelectorAll=()=>['#enroll-identity','#enroll-name','#enroll-submit'].map(get);
  function samples(){run('app.samples=[{file:{name:"one.jpg"},url:"blob:one"},{file:{name:"two.jpg"},url:"blob:two"},{file:{name:"three.jpg"},url:"blob:three"}]');}
  function fill(identity,name){get('#enroll-identity').value=identity;get('#enroll-name').value=name;get('#enroll-role').value='Student';samples();}
  return {context,run,get,requests,serverPeople,revoked,samples,fill};
}

test('sequential new enrollments retain both people and reset the completed form',async()=>{
  const p=page();
  for(const [identity,name] of [['STU-001','Alice'],['STU-002','Bob']]){
    p.run('openEnroll()');p.fill(identity,name);
    await p.run('enroll({preventDefault(){}})');
    assert.equal(p.get('#enroll-dialog').open,false);
    assert.equal(p.get('#enroll-identity').value,'');assert.equal(p.get('#enroll-name').value,'');
    assert.equal(p.run('app.enrollingIdentity'),null);assert.equal(p.run('app.samples.length'),0);
  }
  assert.deepEqual(p.requests.map(request=>[request.identity,request.updateExisting]),[['STU-001','false'],['STU-002','false']]);
  assert.deepEqual(p.serverPeople.map(person=>person.name),['Alice','Bob']);
  assert.equal(p.run('app.people.length'),2);
});

test('a reused new-person ID is rejected before uploading without changing the saved person or form',async()=>{
  const p=page();p.serverPeople.push({identity:'Student',student_id:'Student',name:'Alice',samples:3});
  await p.run('refresh();openEnroll()');p.fill('Student','Bob');
  await p.run('enroll({preventDefault(){}})');
  assert.equal(p.requests.length,0);assert.equal(p.serverPeople[0].name,'Alice');
  assert.match(p.get('#enroll-error').textContent,/already registered.*unique.*Add references/);
  assert.equal(p.get('#enroll-name').value,'Bob');assert.equal(p.run('app.samples.length'),3);
  assert.equal(p.get('#enroll-dialog').open,true);assert.equal(p.get('#enroll-submit').disabled,false);
});

test('duplicate detection also checks registered student IDs distinct from internal identities',async()=>{
  const p=page();p.serverPeople.push({identity:'internal-id',student_id:'STU-001',name:'Alice'});
  await p.run('refresh();openEnroll()');p.fill('STU-001','Bob');
  await p.run('enroll({preventDefault(){}})');
  assert.equal(p.requests.length,0);assert.match(p.get('#enroll-error').textContent,/already registered/);
});

test('Add references is explicit, labels its target and sends the existing identity flag',async()=>{
  const p=page();p.serverPeople.push({identity:'internal-id',student_id:'STU-001',name:'Alice',role:'Student'});
  await p.run('refresh();openEnroll(app.people[0])');
  assert.match(p.get('#enroll-dialog-title').textContent,/Add reference photos for Alice/);
  assert.match(p.get('#enroll-submit').innerHTML,/Add references/);assert.equal(p.get('#enroll-identity').readOnly,true);
  assert.equal(p.get('#enroll-name').readOnly,true);assert.equal(p.get('#enroll-session').readOnly,true);
  assert.equal(p.get('#enroll-role').disabled,true);assert.equal(p.get('#enroll-access').disabled,true);
  assert.match(p.get('#enroll-mode-help').textContent,/use Edit/);
  p.samples();await p.run('enroll({preventDefault(){}})');
  assert.equal(p.requests[0].identity,'internal-id');assert.equal(p.requests[0].profile.student_id,'STU-001');
  assert.equal(p.requests[0].updateExisting,'true');assert.equal(p.serverPeople.length,1);
  p.run('openEnroll()');assert.equal(p.get('#enroll-identity').readOnly,false);
  assert.equal(p.run('app.enrollingIdentity'),null);assert.match(p.get('#enroll-submit').innerHTML,/Enroll person/);
  assert.equal(p.get('#enroll-name').readOnly,false);assert.equal(p.get('#enroll-session').readOnly,false);
  assert.equal(p.get('#enroll-role').disabled,false);assert.equal(p.get('#enroll-access').disabled,false);
});

test('backend duplicate errors keep input and samples available for correcting a stale client ID',async()=>{
  const p=page();p.run('openEnroll();api=async()=>{throw Error("This ID is already registered. Use a unique ID.");};');
  p.fill('STU-001','Bob');await p.run('enroll({preventDefault(){}})');
  assert.match(p.get('#enroll-error').textContent,/already registered/);
  assert.equal(p.get('#enroll-dialog').open,true);assert.equal(p.get('#enroll-identity').value,'STU-001');
  assert.equal(p.get('#enroll-name').value,'Bob');assert.equal(p.run('app.samples.length'),3);
  assert.equal(p.revoked.length,0);assert.equal(p.get('#enroll-submit').disabled,false);
});

test('rejected reference images stay visible with their rejection reasons',async()=>{
  const p=page();p.run('openEnroll();api=async()=>({accepted:0,skipped:3,rejections:["face_too_small"]});');
  p.fill('STU-003','Cara');await p.run('enroll({preventDefault(){}})');
  assert.equal(p.get('#enroll-dialog').open,true);assert.equal(p.run('app.samples.length'),3);
  assert.match(p.get('#enroll-results').innerHTML,/Reference images need another look.*face too small/);
  assert.equal(p.get('#enroll-submit').disabled,false);
});

test('a pending request cannot submit twice or be reused as a second person dialog',async()=>{
  const p=page();p.run('openEnroll();api=(url,options)=>{requests.push({url,options});return new Promise(resolve=>globalThis.finish=resolve);};');
  p.fill('STU-001','Alice');const pending=p.run('enroll({preventDefault(){}})');
  await p.run('enroll({preventDefault(){}})');p.run('openEnroll()');
  assert.equal(p.requests.length,1);assert.equal(p.get('#enroll-identity').value,'STU-001');
  assert.equal(p.run('app.samples.length'),3);assert.equal(p.get('#enroll-submit').disabled,true);
  p.run('finish({identity:"STU-001",accepted:3,skipped:0})');await pending;
  assert.equal(p.run('app.enrollmentBusy'),false);assert.equal(p.get('#enroll-identity').value,'');
  assert.equal(p.get('#enroll-submit').disabled,false);
});
