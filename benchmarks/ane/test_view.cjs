const {chromium}=require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
async function run(){
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try{
    for(const width of [1440,390]){
      const page=await browser.newPage({viewport:{width,height:940},offline:true});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      await page.goto(pathToFileURL(process.argv[2]).href);
      const checks=await page.evaluate(()=>{
        const el=id=>document.getElementById(id),data=JSON.parse(el("data").textContent);
        const change=(id,value)=>{el(id).value=value;el(id).dispatchEvent(new Event("change"))};
        const select=id=>[...el(id).options].map(o=>o.value);
        let checked=0;
        function rows(id,n){
          const rs=el(id).querySelectorAll("tbody tr");
          if(rs.length!==n||/NaN|undefined/.test(el(id).textContent))throw Error(id);
          if(document.documentElement.scrollWidth>innerWidth+1)throw Error("overflow at "+id);
          checked++;
          return rs;
        }
        rows('placement',37);rows('dual',14);rows('soak',5);
        for(const mode of select('cadence')){
          change('cadence',mode);
          for(const batch of select('batch')){
            change('batch',batch);
            for(const key of select('metric')){
              change('metric',key);
              const group=data[mode][batch];
              const rs=rows('performance',group.length);
              rows('accuracy',group.length);
              const value=parseFloat(rs[0].cells[1].textContent.replaceAll(',',''));
              if(!(Math.abs(value-group[0][key])<.0051))throw Error('metric error');
            }
          }
        }
        for(const part of select('part')){
          change('part',part);
          for(const layout of select('layout')){
            change('layout',layout);
            for(const n of select('scan-batch')){change('scan-batch',n);rows('scan',4)}
          }
        }
        return checked;
      });
      assert.deepEqual(errors,[]);
      assert.equal(checks,103);
      console.log(width,checks,"offline checks OK");
      await page.close();
    }
  } finally {await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1})
