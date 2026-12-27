#pragma once
#include "apps.hpp"

inline string default_model075() {
  string root=assets(),trial=join(root,"demo075/chat");
  if(fs::exists(u8(join(trial,"CURRENT")))) return trial;
  return join(root,"demo50/model-example");
}
