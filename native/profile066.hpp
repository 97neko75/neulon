#pragma once
// Included after nl50 and the checkpoint helpers.
inline void write_policy066(const std::string &path,const perf066::Policy &policy) {
  auto tmp=path+".tmp."+std::to_string(perf066::Clock::now().time_since_epoch().count());
  auto contents=perf066::serialize(policy);
  try {
    auto f=open_file(tmp.c_str(),"wb");
    util::need(std::fwrite(contents.data(),1,contents.size(),f.get())==contents.size(),"Policy write failed");
    util::need(std::fclose(f.release())==0,"Policy close failed");
    real050::replace_file(tmp,path);
  } catch(...) {
    std::error_code ec;util::fs::remove(util::u8(tmp),ec);throw;
  }
}
const char *nl50_profile(nl50 *m,const char *prompt,int limit,int warmup,int iterations,
                         const char *policy_path) {
  return guard([&]()->const char * {
    util::need(m && prompt && *prompt && limit>=1 && limit<=512 && warmup>=0 && warmup<=5 &&
               iterations>=1 && iterations<=9,"Invalid performance profile arguments");
    bool save=policy_path && *policy_path;
    util::need(!save || iterations>=3,"Policy calibration requires at least 3 iterations");
    auto mode=perf066::env("NEULON_INFER");
    util::need(mode.empty() || mode=="auto" || mode=="fast",
               "Profiling requires FP32 auto or fast inference");
    util::need(!m->model->compact_quant,"Profiling requires an FP32 model");
    struct Restore {
      gpu::Mode previous=gpu::current_mode();
      ~Restore() {gpu::current_mode()=previous;}
    } restore;
    auto cpu=m->model->fork_inference();
    auto vk=m->model->fork_inference();
    auto machine=perf066::machine_key();
    std::string reason=machine?"":"Vulkan device unavailable";
    auto resident=perf066::env("NEULON_VK_RESIDENT");
    if(!resident.empty() && resident!="1") reason="Vulkan resident mode disabled";
    bool gpu_ok=machine && reason.empty(), parity=true,have_reference=false;
    std::string reference;
    int reference_tokens=0;
    std::vector<perf066::Sample> cs,gs;
    auto run=[&](auto &model,gpu::Mode backend) {
      gpu::current_mode()=backend;
      // Preserve allocated streams, but always measure a complete prompt.
      model->cached_prefix.clear();model->cached_ids.clear();model->cached_prefix_rows=0;
      perf066::Trace trace;
      int n=0;
      auto result=model->generate_messages(model->image_prefix(nullptr),{{"user",prompt}},limit,&n,{},&trace);
      perf066::Sample s;
      s.total=perf066::ms(trace.start);s.prefill=trace.prefill_ms;s.first=trace.first_token_ms;
      s.decode=trace.decode_ms;s.wait=trace.submit_wait_ms;s.copy=trace.host_copy_ms;
      s.dispatches=trace.dispatches;s.uploaded=trace.uploaded;s.downloaded=trace.downloaded;s.tokens=n;
      s.submissions=trace.submissions;s.flushed=trace.flushed;s.invalidated=trace.invalidated;
      s.pipeline_binds=trace.pipeline_binds;s.descriptor_binds=trace.descriptor_binds;
      if(backend==gpu::Mode::Vulkan)
        util::need(trace.backend=="vulkan","Vulkan did not execute the complete request");
      if(backend==gpu::Mode::Cpu) {
        if(!have_reference) {reference=result;reference_tokens=n;have_reference=true;}
        else if(reference!=result || reference_tokens!=n) parity=false;
      } else if(!have_reference || reference!=result || reference_tokens!=n) parity=false;
      return s;
    };
    for(int i=0;i<warmup+iterations;i++) {
      auto cpu_run=[&] {auto s=run(cpu,gpu::Mode::Cpu);if(i>=warmup) cs.push_back(s);};
      auto gpu_run=[&] {
        if(!gpu_ok) return;
        try {auto s=run(vk,gpu::Mode::Vulkan);if(i>=warmup) gs.push_back(s);}
        catch(const std::exception &e) {gpu_ok=false;gs.clear();reason=e.what();}
      };
      // Alternate order after the initial CPU reference is established.
      if(i%2 && have_reference) {gpu_run();cpu_run();}
      else {cpu_run();gpu_run();}
    }
    std::vector<double> ct,gt;
    for(auto &s:cs) ct.push_back(s.total);
    for(auto &s:gs) gt.push_back(s.total);
    double cm=perf066::percentile(ct,.5),gm=perf066::percentile(gt,.5);
    std::string recommendation="unavailable";
    if(gpu_ok && !parity) reason="CPU and Vulkan greedy outputs differ";
    else if(gpu_ok && reference_tokens<1) reason="At least one generated token is required for calibration";
    else if(gpu_ok) {
      recommendation=(gm>0 && cm/gm>=1.10 && cm-gm>=.2)?"vulkan":"cpu";
      reason="Median full-request latency; Vulkan requires at least 10% and 0.2 ms improvement";
    }
    bool written=false;
    if(save && recommendation!="unavailable") {
      omni::Ids ids{0};uni20::append_message(ids,{"user",prompt},m->model->base->tok);ids.push_back(3);
      int cap=infer050::context_limit(m->model->base->weights->model.c.context)-2;
      int effective=std::min(limit,cap-int(ids.size()));
      util::need(effective>=1 && m->model->fingerprint && machine,"Invalid calibration identity");
      perf066::Policy p{m->model->fingerprint,machine,perf066::bucket(int(ids.size())),
                         perf066::bucket(effective),recommendation};
      write_policy066(policy_path,p);written=true;
    }
    std::ostringstream out;out<<std::setprecision(8)
      <<"{\"scope\":\"NEULM050-text\",\"warmup\":"<<warmup<<",\"iterations\":"<<iterations
      <<",\"cpu\":"<<perf066::summary(cs)<<",\"vulkan\":"<<perf066::summary(gs)
      <<",\"parity\":"<<(gpu_ok && parity?"true":"false")<<",\"speedup\":";
    if(gpu_ok && gm>0) out<<cm/gm;else out<<"null";
    out<<",\"recommendation\":"<<util::quote(recommendation)<<",\"reason\":"<<util::quote(reason)
      <<",\"policy_written\":"<<(written?"true":"false")<<",\"peak_rss_bytes\":"<<metrics056::peak_bytes()<<"}";
    m->result=out.str();return m->result.c_str();
  },(const char *)nullptr);
}
