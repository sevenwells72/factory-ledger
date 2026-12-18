const test = require('node:test');
const {promisify} = require('node:util');
const {execFile} = require('node:child_process');

for(const lang of ['en','es']){
  test('Receive through short shipment and reversal on a phone, '+lang,{timeout:180000},async()=>{
    await promisify(execFile)(process.execPath,['tests/visual/run-phone-day.mjs',lang],{timeout:165000});
  });
}
