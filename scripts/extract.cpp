// Streaming reader for the pinned export-0.11 XML layout in 7z archives.
// P records carry the maximum pre-cutoff (timestamp, revision ID) per page.
// R records prefix each requested XML block with its byte length.
#include <bits/stdc++.h>
using namespace std;
extern "C" {
void *archive_read_new();
int archive_read_support_format_7zip(void *);
int archive_read_open_filename(void *, const char *, size_t);
int archive_read_next_header(void *, void **);
long archive_read_data(void *, void *, size_t);
long archive_entry_size(void *);
int archive_read_free(void *);
}
string field(string_view s, string tag) {
  string op = "<" + tag + ">";
  auto a = s.find(op);
  if (a == s.npos)
    throw runtime_error(tag);
  a += op.size();
  auto b = s.find("</" + tag + ">", a);
  if (b == s.npos)
    throw runtime_error(tag);
  return string(s.substr(a, b - a));
}
void require(bool ok) {
  if (!ok) throw runtime_error("Check input IDs, archive integrity and XML layout");
}
int main(int argc, char **argv) {
  require(argc == 3);
  ifstream in("rebuild/ids");
  unordered_set<int> pages, revs;
  int p, r;
  while (in >> p >> r) {
    pages.insert(p);
    revs.insert(r);
  }
  require(!revs.empty());
  auto a = archive_read_new();
  archive_read_support_format_7zip(a);
  require(archive_read_open_filename(a, argv[1], 1 << 20) == 0);
  ofstream out(argv[2], ios::binary);
  out.exceptions(ios::badbit | ios::failbit);
  void *entry;
  int rc;
  long total = 0, np = 0, nr = 0, matched = 0, nsel = 0;
  vector<char> buf(1 << 24);
  while ((rc = archive_read_next_header(a, &entry)) == 0) {
    long count = 0;
    size_t held = 0;
    bool selected = false, inside = false;
    string title, ns, latest;
    int last = 0;
    for (;;) {
      auto got = archive_read_data(a, buf.data() + held, buf.size() - held);
      require(got >= 0);
      if (!got)
        break;
      count += got;
      string_view s(buf.data(), got + held);
      size_t pos = 0;
      while (pos < s.size()) {
        if (!inside) {
          auto i = s.find("<page>", pos);
          if (i == s.npos) {
            pos = max(pos, s.size() - min(s.size(), 6ul));
            break;
          }
          auto j = s.find("</id>", i);
          if (j == s.npos) {
            pos = i;
            break;
          }
          auto header = s.substr(i, j + 5 - i);
          p = stoi(field(header, "id"));
          selected = pages.count(p);
          inside = true;
          np++;
          if (selected) {
            title = field(header, "title");
            ns = field(header, "ns");
            latest = "";
            last = 0;
            nsel++;
          }
          pos = j + 5;
        } else if (!selected) {
          auto j = s.find("</page>", pos);
          if (j == s.npos) {
            pos = max(pos, s.size() - min(s.size(), 7ul));
            break;
          }
          inside = false;
          pos = j + 7;
        } else {
          auto i = s.find('<', pos);
          if (i == s.npos) {
            pos = s.size();
            break;
          }
          if (s.size() - i < 11) {
            pos = i;
            break;
          }
          if (s.substr(i, 7) == "</page>") {
            out << "P\t" << p << "\t" << last << "\t" << latest << "\t" << ns
                << "\t" << title << "\n";
            inside = false;
            pos = i + 7;
            continue;
          }
          if (s.substr(i, 10) != "<revision>") {
            pos = i + 1;
            continue;
          }
          auto j = s.find("</revision>", i);
          if (j == s.npos) {
            pos = i;
            break;
          }
          auto block = s.substr(i, j + 11 - i);
          nr++;
          r = stoi(field(block, "id"));
          string t = field(block, "timestamp");
          if (t < "2026-01-01T00:00:00Z" && tie(t, r) > tie(latest, last)) {
            last = r;
            latest = t;
          }
          if (revs.count(r)) {
            out << "R\t" << p << "\t" << r << "\t" << t << "\t" << block.size()
                << "\n";
            out.write(block.data(), block.size());
            matched++;
          }
          pos = j + 11;
        }
      }
      held = s.size() - pos;
      if (held)
        memmove(buf.data(), buf.data() + pos, held);
      if (held == buf.size())
        throw runtime_error("oversized revision");
    }
    require(!inside && count == archive_entry_size(entry));
    total += count;
  }
  require(rc == 1 && total > 0 && np > 0);
  archive_read_free(a);
  out.close();
  cout << total << " " << np << " " << nsel << " " << nr << " " << matched
       << endl;
}
