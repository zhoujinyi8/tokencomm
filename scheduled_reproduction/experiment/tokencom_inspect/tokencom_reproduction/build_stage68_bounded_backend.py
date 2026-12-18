"""Build a separately named, boundary-instrumented diagnostic rANS extension.

The original CompressAI source and binaries are read-only inputs. No claim that
this small diagnostic patch provides a complete hostile-input decoder is made.
"""
import hashlib,json,os,subprocess,sys,sysconfig
from pathlib import Path
from datetime import datetime,timezone
import pybind11
r=Path(__file__).resolve().parent;work=r.parents[1]
source=work/'cheng_build/compressai-1.2.8'
target=work/'cheng_build/stage68_bounded';target.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
inputs=[source/'compressai/cpp_exts/rans/rans_interface.cpp',source/'compressai/cpp_exts/rans/rans_interface.hpp',source/'third_party/ryg_rans/rans64.h']
before={str(p):sha(p) for p in inputs}
cpp,hpp,h=[p.read_text(encoding='utf-8') for p in inputs]
guard='''
#include <cstring>
#include <stdexcept>
#include <string>
// Diagnostic variant: per-thread active stream, reset on every public entry.
inline thread_local uintptr_t stage68_begin = 0, stage68_end = 0;
inline void stage68_config(const std::string &s) {
  if (s.size() < 8 || s.size() % 4)
    throw std::runtime_error("boundary_format: require >=8 bytes and word alignment");
  stage68_begin = reinterpret_cast<uintptr_t>(s.data());
  stage68_end = stage68_begin + s.size();
}
inline uint32_t stage68_read(uint32_t **p, const char *site) {
  uintptr_t at = reinterpret_cast<uintptr_t>(*p);
  if (!stage68_begin || at < stage68_begin || at > stage68_end || stage68_end-at < 4)
    throw std::runtime_error(std::string("boundary_eof: site=")+site+
      " consumed_bytes="+std::to_string(at-stage68_begin)+
      " available_bytes="+std::to_string(stage68_end-stage68_begin));
  uint32_t v; std::memcpy(&v, reinterpret_cast<void*>(at), 4);
  *p = reinterpret_cast<uint32_t*>(at+4); return v;
}
'''
# Keep upstream licensing text in all generated copies.
marker='static inline void Rans64DecInit'
assert h.count(marker)==1;h=h.replace(marker,guard+'\n'+marker)
old='''    x  = (uint64_t) ((*pptr)[0]) << 0;
    x |= (uint64_t) ((*pptr)[1]) << 32;
    *pptr += 2;'''
assert old in h;h=h.replace(old,'''    x  = (uint64_t) stage68_read(pptr, "init-low");
    x |= (uint64_t) stage68_read(pptr, "init-high") << 32;''')
old='''        x = (x << 32) | **pptr;
        *pptr += 1;'''
assert h.count(old)==2;h=h.replace(old,'''        x = (x << 32) | stage68_read(pptr, "renormalize");''')
old='''    x = (x << 32) | **pptr;
    *pptr += 1;'''
assert cpp.count(old)==1;cpp=cpp.replace(old,'''    x = (x << 32) | stage68_read(pptr, "bypass");''')
cpp=cpp.replace('  uint32_t *ptr = (uint32_t *)encoded.data();','  stage68_config(encoded);\n  uint32_t *ptr = (uint32_t *)encoded.data();')
cpp=cpp.replace('  _stream = encoded;','  stage68_config(encoded);\n  _stream = encoded;\n  stage68_config(_stream);')
cpp=cpp.replace('  assert(_ptr != nullptr);','  stage68_config(_stream);\n  assert(_ptr != nullptr);')
assert cpp.count('      int32_t raw_val = 0;')==2
cpp=cpp.replace('      int32_t raw_val = 0;','      if (n_bypass > 8) throw std::runtime_error("boundary_bypass_width: exceeds 32-bit representation");\n      uint32_t raw_val = 0;')
cpp=cpp.replace('raw_val |= val << (j * bypass_precision);','raw_val |= static_cast<uint32_t>(val) << (j * bypass_precision);')
cpp=cpp.replace('PYBIND11_MODULE(ans, m)','PYBIND11_MODULE(ans_bound68, m)').replace('"compressai.ans"','"ans_bound68"')
for cls in ('BufferedRansEncoder','RansEncoder','RansDecoder'):
    cpp=cpp.replace(f'(m, "{cls}")',f'(m, "{cls}", py::module_local())')
for name,value in [('rans_interface.cpp',cpp),('rans_interface.hpp',hpp),('rans64.h',h)]:
    (target/name).write_text(value,encoding='utf-8')
compiler=work/'cheng_build/llvm-mingw-20261117-ucrt-x86_64/bin/x86_64-w64-mingw32-clang++.exe'
os.environ['PATH']=str(compiler.parent)+os.pathsep+os.environ['PATH']
output=target/('ans_bound68'+sysconfig.get_config_var('EXT_SUFFIX'))
args=[str(compiler),'-shared','-O3','-std=c++17',f'-I{Path(sys.base_prefix)/"include"}',f'-I{pybind11.get_include()}',f'-I{target}',str(target/'rans_interface.cpp'),str(Path(sys.base_prefix)/'libs/python310.lib'),'-o',str(output)]
subprocess.run(args,check=True)
assert before=={str(p):sha(p) for p in inputs}
v=dict(stage=68,created_utc=datetime.now(timezone.utc).isoformat(),builder_sha256=sha(__file__),original_source_sha256=before,original_sources_unchanged=True,
 generated_sources_sha256={p.name:sha(p) for p in target.glob('*') if p.suffix in ('.cpp','.hpp','.h')},
 output=str(output),binary_sha256=sha(output),compiler_sha256=sha(compiler),arguments=args,
 diagnostic_variant_only=True,original_backend_overwritten=False,complete_hostile_input_safety_claim=False)
(r/'runs/stage68_native_build.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v,indent=2))
