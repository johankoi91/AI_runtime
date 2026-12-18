const {chromium}=require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
async function run(){
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try {
    for(const width of [1440,390]){
      const page=await browser.newPage({viewport:{width,height:960},offline:true});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      await page.goto(pathToFileURL(process.argv[2]).href);
      const checks=await page.evaluate(()=>{
        const el=id=>document.getElementById(id),data=JSON.parse(el("data").textContent);
        const select=(id,val)=>{el(id).value=val; el(id).dispatchEvent(new Event("change"))};
        let n=0;
        const verify=(id,expected)=>{
          if(el(id).querySelectorAll("tbody tr").length!==expected ||
             /undefined|NaN/.test(el(id).textContent))throw Error(id);
          if(document.documentElement.scrollWidth>innerWidth+1)throw Error("overflow");
          n++;
        };
        for(const opt of el("fp-batch").options){
          select("fp-batch",opt.value);verify("float",4);verify("placement",2);
          const rows=data["float-paced"][opt.value];
          for(const i of [0,1]){
            const wins=rows[i+2].wall_saved_us_by_round.filter(v=>v>0).length;
            if(el("placement").tBodies[0].rows[i].cells[5].textContent!==wins+" / 4")throw Error("paired wins");
          }
          const target=data["float-paced"][opt.value][3].gpu_us;
          const shown=el("float").tBodies[0].rows[3].cells[1].textContent;
          if(Math.abs(Number(shown.replaceAll(",",""))-target)>.0051)throw Error("FP32 values");
        }
        for(const b of el("batch").options)for(const m of el("metric").options){
          select("batch",b.value); select("metric",m.value);
          verify("performance",6);verify("accuracy",6);
        }
        for(const o of el("hot-batch").options){select("hot-batch",o.value);verify("half",4)}
        for(const o of el("op").options){
          select("op",o.value);
          for(const w of el("width").options){select("width",w.value);verify("sweep",5)}
        }
        return n;
      });
      assert.equal(checks,131);assert.deepEqual(errors,[]);
      console.log(width,checks,"checks passed");
      await page.close();
    }
  } finally {await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1});
