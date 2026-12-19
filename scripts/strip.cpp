#include <bits/stdc++.h>
using namespace std;
extern "C" int strip(const char *input, int n, char *dst) {
  string_view s(input, n);
  string res;
  vector<pair<char, size_t>> levels;
  auto close = [&](char c) {
    if (!levels.empty() && levels.back().first == c) {
      auto a = levels.back().second;
      levels.pop_back();
      if (c != 'l') {
        res.resize(a);
        res += ' ';
      } else {
        auto link = string_view(res).substr(a);
        auto sep = link.find('|');
        auto title = link.substr(0, sep);
        auto colon = title.find(':');
        string prefix = string(title.substr(0, colon));
        for (char &ch : prefix)
          ch = tolower((unsigned char)ch);
        if (colon != title.npos &&
            (prefix == "file" || prefix == "image" || prefix == "hình" ||
             prefix == "tập tin" || prefix == "tập_tin" ||
             prefix == "thể loại" || prefix == "thể_loại" ||
             prefix == "media" || prefix == "category" || prefix == "ảnh" ||
             prefix == "hÌnh" || prefix == "en" || prefix == "commons")) {
          res.resize(a);
          res += ' ';
        } else if (sep != link.npos)
          res.erase(a, link.rfind('|') + 1);
      }
      return true;
    }
    return false;
  };
  for (int i = 0; i < n;) {
    if (s[i] == '<' && s.substr(i, 4) == "<!--") {
      auto j = s.find("-->", i + 4);
      if (j != s.npos) {
        i = j + 3;
        continue;
      }
    }
    if (s[i] == '<') {
      auto j = s.find('>', i + 1);
      if (j != s.npos && j - i < 2000) {
        int k = i + 1;
        while (k < j && isalpha((unsigned char)s[k]))
          k++;
        if (k > i + 1) {
          string name(s.substr(i + 1, k - i - 1));
          for (char &c : name)
            c = tolower(c);
          if (name == "ref" || name == "gallery" || name == "table" ||
              name == "math" || name == "references" ||
              name == "syntaxhighlight" || name == "source" ||
              name == "timeline" || name == "imagemap" || name == "mapframe" ||
              name == "style" || name == "score" || name == "code") {
            if (s[j - 1] != '/') {
              string end = "</" + name + ">";
              const char *q = strcasestr(input + j + 1, end.c_str());
              if (q) {
                i = q - input + end.size();
                res += ' ';
                continue;
              }
            }
            i = j + 1;
            res += ' ';
            continue;
          }
        }
      }
    }
    if (i + 1 < n) {
      auto two = s.substr(i, 2);
      if (two == "{{" || two == "{|" || two == "[[") {
        levels.emplace_back(two == "{{"   ? 't'
                            : two == "{|" ? 'b'
                                          : 'l',
                            res.size());
        i += 2;
        continue;
      }
      if (two == "}}" || two == "|}") {
        while (!levels.empty() && levels.back().first == 'l')
          levels.pop_back();
      }
      if ((two == "}}" && close('t')) || (two == "|}" && close('b')) ||
          (two == "]]" && close('l'))) {
        i += 2;
        continue;
      }
    }
    res += s[i++];
  }
  memcpy(dst, res.data(), res.size());
  return res.size();
}
