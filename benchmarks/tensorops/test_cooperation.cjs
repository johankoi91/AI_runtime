const {chromium}=require(process.env.PLAYWRIGHT_MODULE || "playwright");
const assert=require("node:assert/strict");
const {pathToFileURL}=require("node:url");
async function run(){
  const browser=await chromium.launch({channel:"chrome",headless:true});
  try{
    for(const width of [1440,390]){
      const page=await browser.newPage({viewport:{width,height:940},offline:true});
      const errors=[];page.on("pageerror",e=>errors.push(e.message));
      await page.goto(pathToFileURL(process.argv[2]).href);
      const checks=await page.evaluate(()=>{
        const el=id=>document.getElementById(id),data=JSON.parse(el("data").textContent);
        const select=(id,val)=>{el(id).value=val; el(id).dispatchEvent(new Event("change"))};
        const rows=id=>{
          const list=el(id).querySelectorAll("tbody tr");
          if(list.length!==2||/undefined|NaN/.test(el(id).textContent))throw Error(id);
          if(document.documentElement.scrollWidth>innerWidth+1)throw Error("overflow "+id);
          return list;
        };
        let checks=0;
        for(const o of el("stage").options){
          select("stage",o.value);
          const src=+o.value<0?data.whole:data.stages[+o.value];
          for(const [i,key] of ["auto","shader"].entries()){
            const cpu=Number(rows("comparison")[i].cells[1].textContent);
            if(!(Math.abs(cpu-src[key].cpu_ms_per_audio_s)<.00051))throw Error("wrong CPU");
            const changes=Number(rows("dispatch")[i].cells[6].textContent.replaceAll(",",""));
            if(changes!==src[key].switches)throw Error("wrong transition count");
          }
          ++checks;
        }
        for(const w of el("width").options){
          select("width",w.value);rows("actual");++checks;
        }
        if(el("timeline").children.length!==18)throw Error("timeline");
        return checks;
      });
      assert(checks>=33);
      await page.locator("#timeline button").nth(13).click({timeout:3000});
      assert.equal(await page.locator("#stage").inputValue(),"13");
      assert.deepEqual(errors,[]);console.log(width,checks,"selections and timeline OK");
      await page.close();
    }
  }finally{await browser.close();}
}
run().catch(e=>{console.error(e);process.exitCode=1});
