#include <fstream>
#include <iostream>
#include <string>

static const char *W_NS =
    "xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\" "
    "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\" "
    "xmlns:m=\"http://schemas.openxmlformats.org/officeDocument/2006/math\"";

static bool write(const std::string &path, const std::string &text) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    std::cerr << "cannot write " << path << "\n";
    return false;
  }
  f << text;
  return bool(f);
}

static std::string rpr(const std::string &font, int half_pt, bool bold, bool italic) {
  std::string s = "<w:rPr>";
  if (!font.empty())
    s += "<w:rFonts w:ascii=\"" + font + "\" w:hAnsi=\"" + font + "\" w:cs=\"" + font + "\" w:eastAsia=\"" + font + "\"/>";
  if (bold) s += "<w:b/><w:bCs/>";
  if (italic) s += "<w:i/><w:iCs/>";
  if (half_pt) s += "<w:sz w:val=\"" + std::to_string(half_pt) + "\"/><w:szCs w:val=\"" + std::to_string(half_pt) + "\"/>";
  return s + "</w:rPr>";
}

static std::string pstyle(const std::string &id, const std::string &name, const std::string &based,
                          const std::string &ppr, const std::string &rp, bool custom = true) {
  std::string s = "<w:style w:type=\"paragraph\"";
  if (custom) s += " w:customStyle=\"1\"";
  s += " w:styleId=\"" + id + "\"><w:name w:val=\"" + name + "\"/>";
  if (!based.empty()) s += "<w:basedOn w:val=\"" + based + "\"/>";
  s += "<w:qFormat/><w:pPr>" + ppr + "</w:pPr>" + rp + "</w:style>";
  return s;
}

static std::string styles() {
  const std::string tnr = "Times New Roman";
  const std::string box =
      "<w:pBdr><w:top w:val=\"single\" w:sz=\"4\" w:space=\"4\" w:color=\"808080\"/>"
      "<w:left w:val=\"single\" w:sz=\"4\" w:space=\"4\" w:color=\"808080\"/>"
      "<w:bottom w:val=\"single\" w:sz=\"4\" w:space=\"4\" w:color=\"808080\"/>"
      "<w:right w:val=\"single\" w:sz=\"4\" w:space=\"4\" w:color=\"808080\"/></w:pBdr>"
      "<w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"F2F2F2\"/>";
  const std::string noind = "<w:ind w:left=\"0\" w:right=\"0\" w:firstLine=\"0\"/>";
  std::string s;
  s += "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<w:styles ";
  s += W_NS;
  s += "><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii=\"" + tnr + "\" w:hAnsi=\"" + tnr + "\" w:cs=\"" + tnr +
       "\" w:eastAsia=\"" + tnr + "\"/><w:sz w:val=\"26\"/><w:szCs w:val=\"26\"/><w:lang w:val=\"vi-VN\" w:eastAsia=\"en-US\" w:bidi=\"ar-SA\"/></w:rPr></w:rPrDefault>"
       "<w:pPrDefault><w:pPr><w:spacing w:before=\"0\" w:after=\"120\" w:line=\"360\" w:lineRule=\"auto\"/><w:jc w:val=\"both\"/></w:pPr></w:pPrDefault></w:docDefaults>";
  s += "<w:style w:type=\"paragraph\" w:default=\"1\" w:styleId=\"Normal\"><w:name w:val=\"Normal\"/><w:qFormat/></w:style>";
  s += pstyle("BodyText", "Body Text", "Normal", "<w:ind w:firstLine=\"567\"/>", "", false);
  s += pstyle("FirstParagraph", "First Paragraph", "BodyText", "", "");
  s += pstyle("Compact", "Compact", "Normal", "<w:spacing w:before=\"0\" w:after=\"40\"/>", "");
  s += pstyle("TableText", "Table Text", "Normal", noind + "<w:spacing w:before=\"20\" w:after=\"20\" w:line=\"240\" w:lineRule=\"auto\"/><w:jc w:val=\"left\"/>",
              rpr("", 24, false, false));
  s += pstyle("Title", "Title", "Normal", "<w:spacing w:before=\"240\" w:after=\"240\"/><w:jc w:val=\"center\"/>", rpr("", 36, true, false), false);
  s += pstyle("Subtitle", "Subtitle", "Normal", "<w:jc w:val=\"center\"/>", rpr("", 28, false, false), false);
  s += pstyle("Author", "Author", "Normal", "<w:jc w:val=\"center\"/>", "");
  s += pstyle("Date", "Date", "Normal", "<w:jc w:val=\"center\"/>", "", false);
  const char *hid[] = {"Heading1", "Heading2", "Heading3", "Heading4"};
  const char *hname[] = {"heading 1", "heading 2", "heading 3", "heading 4"};
  for (int i = 0; i < 4; ++i) {
    std::string ppr = "<w:keepNext/><w:keepLines/>";
    if (i == 0) ppr += "<w:pageBreakBefore/><w:spacing w:before=\"0\" w:after=\"360\"/><w:jc w:val=\"center\"/>";
    else ppr += "<w:spacing w:before=\"240\" w:after=\"120\"/><w:jc w:val=\"left\"/>";
    ppr += "<w:outlineLvl w:val=\"" + std::to_string(i) + "\"/>";
    const int sz[] = {32, 28, 26, 26};
    s += pstyle(hid[i], hname[i], "Normal", ppr, rpr("", sz[i], true, i == 3), false);
  }
  s += pstyle("BlockText", "Block Text", "BodyText", "<w:ind w:left=\"567\" w:right=\"567\" w:firstLine=\"0\"/>", rpr("", 0, false, true), false);
  s += pstyle("FootnoteText", "footnote text", "Normal", "<w:spacing w:after=\"0\" w:line=\"240\" w:lineRule=\"auto\"/>", rpr("", 20, false, false), false);
  s += pstyle("Caption", "caption", "Normal", "<w:jc w:val=\"center\"/>", rpr("", 24, false, true), false);
  s += pstyle("ImageCaption", "Image Caption", "Caption", "<w:spacing w:before=\"60\" w:after=\"240\"/><w:jc w:val=\"center\"/>", rpr("", 24, false, true));
  s += pstyle("TableCaption", "Table Caption", "Caption", noind + "<w:keepNext/><w:spacing w:before=\"240\" w:after=\"120\"/><w:jc w:val=\"center\"/>", rpr("", 24, false, false));
  s += pstyle("Figure", "Figure", "Normal", "<w:keepNext/><w:jc w:val=\"center\"/>", "");
  s += pstyle("CaptionedFigure", "Captioned Figure", "Figure", "<w:keepNext/><w:jc w:val=\"center\"/>", "");
  s += pstyle("SourceCode", "Source Code", "Normal",
              noind + "<w:wordWrap w:val=\"off\"/><w:spacing w:before=\"0\" w:after=\"0\" w:line=\"220\" w:lineRule=\"exact\"/><w:jc w:val=\"left\"/>" + box,
              rpr("Consolas", 20, false, false));
  s += pstyle("CodeCaption", "Code Caption", "Normal", noind + "<w:keepNext/><w:spacing w:before=\"240\" w:after=\"0\"/><w:jc w:val=\"left\"/>",
              rpr("", 24, true, false));
  s += pstyle("CodeSource", "Code Source", "Normal", noind + "<w:keepNext/><w:spacing w:before=\"0\" w:after=\"60\"/><w:jc w:val=\"left\"/>",
              rpr("", 22, false, true));
  s += pstyle("Bia", "Bia", "Normal", noind + "<w:spacing w:after=\"120\"/><w:jc w:val=\"center\"/>", "");
  s += pstyle("TieuDePhu", "Tieu De Phu", "Normal", noind + "<w:keepNext/><w:pageBreakBefore/><w:spacing w:before=\"0\" w:after=\"360\"/><w:jc w:val=\"center\"/>",
              rpr("", 32, true, false));
  s += pstyle("DanhMuc", "Danh Muc", "Normal", noind + "<w:spacing w:after=\"60\"/><w:jc w:val=\"left\"/>", "");
  s += pstyle("TOCHeading", "TOC Heading", "Normal", "<w:jc w:val=\"center\"/>", rpr("", 32, true, false), false);
  for (int i = 1; i <= 3; ++i) {
    std::string ind = std::to_string((i - 1) * 284);
    s += pstyle("TOC" + std::to_string(i), "toc " + std::to_string(i), "Normal",
                "<w:tabs><w:tab w:val=\"right\" w:leader=\"dot\" w:pos=\"9071\"/></w:tabs><w:spacing w:after=\"60\"/><w:ind w:left=\"" + ind +
                    "\" w:firstLine=\"0\"/><w:jc w:val=\"left\"/>",
                rpr("", 0, i == 1, false), false);
  }
  s += pstyle("TableofFigures", "table of figures", "Normal",
              "<w:tabs><w:tab w:val=\"right\" w:leader=\"dot\" w:pos=\"9071\"/></w:tabs><w:spacing w:after=\"60\"/><w:ind w:left=\"0\" w:firstLine=\"0\"/><w:jc w:val=\"left\"/>",
              "", false);
  s += "<w:style w:type=\"character\" w:default=\"1\" w:styleId=\"DefaultParagraphFont\"><w:name w:val=\"Default Paragraph Font\"/><w:uiPriority w:val=\"1\"/><w:semiHidden/></w:style>";
  s += "<w:style w:type=\"character\" w:customStyle=\"1\" w:styleId=\"BodyTextChar\"><w:name w:val=\"Body Text Char\"/><w:basedOn w:val=\"DefaultParagraphFont\"/></w:style>";
  s += "<w:style w:type=\"character\" w:customStyle=\"1\" w:styleId=\"VerbatimChar\"><w:name w:val=\"Verbatim Char\"/><w:basedOn w:val=\"DefaultParagraphFont\"/>" +
       rpr("Consolas", 22, false, false) + "</w:style>";
  s += "<w:style w:type=\"character\" w:styleId=\"FootnoteReference\"><w:name w:val=\"footnote reference\"/><w:basedOn w:val=\"DefaultParagraphFont\"/><w:rPr><w:vertAlign w:val=\"superscript\"/></w:rPr></w:style>";
  s += "<w:style w:type=\"character\" w:styleId=\"Hyperlink\"><w:name w:val=\"Hyperlink\"/><w:basedOn w:val=\"DefaultParagraphFont\"/><w:rPr><w:color w:val=\"1F3864\"/></w:rPr></w:style>";
  s += "<w:style w:type=\"table\" w:default=\"1\" w:styleId=\"TableNormal\"><w:name w:val=\"Normal Table\"/><w:semiHidden/><w:tblPr><w:tblInd w:w=\"0\" w:type=\"dxa\"/>"
       "<w:tblCellMar><w:top w:w=\"0\" w:type=\"dxa\"/><w:left w:w=\"108\" w:type=\"dxa\"/><w:bottom w:w=\"0\" w:type=\"dxa\"/><w:right w:w=\"108\" w:type=\"dxa\"/></w:tblCellMar></w:tblPr></w:style>";
  s += "<w:style w:type=\"table\" w:styleId=\"Table\"><w:name w:val=\"Table\"/><w:basedOn w:val=\"TableNormal\"/><w:tblPr><w:jc w:val=\"center\"/>"
       "<w:tblBorders><w:top w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"000000\"/><w:left w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"000000\"/>"
       "<w:bottom w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"000000\"/><w:right w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"000000\"/>"
       "<w:insideH w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"000000\"/><w:insideV w:val=\"single\" w:sz=\"4\" w:space=\"0\" w:color=\"000000\"/></w:tblBorders>"
       "<w:tblCellMar><w:top w:w=\"28\" w:type=\"dxa\"/><w:left w:w=\"85\" w:type=\"dxa\"/><w:bottom w:w=\"28\" w:type=\"dxa\"/><w:right w:w=\"85\" w:type=\"dxa\"/></w:tblCellMar></w:tblPr>"
       "<w:tblStylePr w:type=\"firstRow\"><w:pPr><w:keepNext/></w:pPr><w:rPr><w:b/><w:bCs/></w:rPr><w:tblPr/><w:tcPr><w:shd w:val=\"clear\" w:color=\"auto\" w:fill=\"D9D9D9\"/></w:tcPr></w:tblStylePr></w:style>";
  s += "</w:styles>\n";
  return s;
}

static std::string document() {
  std::string s = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<w:document ";
  s += W_NS;
  s += "><w:body><w:p><w:r><w:t>reference</w:t></w:r></w:p>"
       "<w:sectPr><w:footerReference w:type=\"default\" r:id=\"rIdFooter1\"/>"
       "<w:pgSz w:w=\"11906\" w:h=\"16838\"/>"
       "<w:pgMar w:top=\"1134\" w:right=\"1134\" w:bottom=\"1134\" w:left=\"1701\" w:header=\"709\" w:footer=\"709\" w:gutter=\"0\"/>"
       "<w:cols w:space=\"708\"/></w:sectPr></w:body></w:document>\n";
  return s;
}

static std::string footer() {
  std::string s = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<w:ftr ";
  s += W_NS;
  s += "><w:p><w:pPr><w:jc w:val=\"center\"/></w:pPr>"
       "<w:r><w:fldChar w:fldCharType=\"begin\"/></w:r><w:r><w:instrText xml:space=\"preserve\"> PAGE </w:instrText></w:r>"
       "<w:r><w:fldChar w:fldCharType=\"separate\"/></w:r><w:r><w:t>1</w:t></w:r><w:r><w:fldChar w:fldCharType=\"end\"/></w:r></w:p></w:ftr>\n";
  return s;
}

static std::string settings() {
  std::string s = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n<w:settings ";
  s += W_NS;
  s += "><w:zoom w:percent=\"100\"/><w:updateFields w:val=\"true\"/><w:defaultTabStop w:val=\"720\"/>"
       "<w:characterSpacingControl w:val=\"doNotCompress\"/>"
       "<m:mathPr><m:mathFont m:val=\"Cambria Math\"/><m:brkBin m:val=\"before\"/><m:brkBinSub m:val=\"--\"/><m:smallFrac m:val=\"0\"/>"
       "<m:dispDef/><m:lMargin m:val=\"0\"/><m:rMargin m:val=\"0\"/><m:defJc m:val=\"centerGroup\"/><m:wrapIndent m:val=\"1440\"/>"
       "<m:intLim m:val=\"subSup\"/><m:naryLim m:val=\"undOvr\"/></m:mathPr>"
       "<w:themeFontLang w:val=\"vi-VN\"/><w:compat><w:compatSetting w:name=\"compatibilityMode\" w:uri=\"http://schemas.microsoft.com/office/word\" w:val=\"15\"/></w:compat>"
       "</w:settings>\n";
  return s;
}

static std::string rels() {
  const std::string base = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/";
  auto rel = [&](const std::string &id, const std::string &type, const std::string &target) {
    return "<Relationship Id=\"" + id + "\" Type=\"" + base + type + "\" Target=\"" + target + "\"/>";
  };
  return "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\n"
         "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">" +
         rel("rId1", "numbering", "numbering.xml") + rel("rId2", "styles", "styles.xml") + rel("rId3", "settings", "settings.xml") +
         rel("rId4", "webSettings", "webSettings.xml") + rel("rId5", "fontTable", "fontTable.xml") + rel("rId6", "theme", "theme/theme1.xml") +
         rel("rId7", "footnotes", "footnotes.xml") + rel("rId8", "comments", "comments.xml") + rel("rIdFooter1", "footer", "footer1.xml") +
         "</Relationships>\n";
}

static std::string content_types(const std::string &old) {
  const std::string add =
      "<Override PartName=\"/word/footer1.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml\"/>";
  if (old.find("/word/footer1.xml") != std::string::npos) return old;
  size_t p = old.rfind("</Types>");
  if (p == std::string::npos) return "";
  return old.substr(0, p) + add + old.substr(p);
}

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: mau_word <unzipped reference.docx dir>\n";
    return 2;
  }
  const std::string d = argv[1];
  std::ifstream ct_in(d + "/[Content_Types].xml", std::ios::binary);
  if (!ct_in) {
    std::cerr << "missing [Content_Types].xml in " << d << "\n";
    return 2;
  }
  std::string ct((std::istreambuf_iterator<char>(ct_in)), std::istreambuf_iterator<char>());
  std::string ct2 = content_types(ct);
  if (ct2.empty()) {
    std::cerr << "bad [Content_Types].xml\n";
    return 2;
  }
  bool ok = write(d + "/[Content_Types].xml", ct2) && write(d + "/word/styles.xml", styles()) &&
            write(d + "/word/document.xml", document()) && write(d + "/word/footer1.xml", footer()) &&
            write(d + "/word/settings.xml", settings()) && write(d + "/word/_rels/document.xml.rels", rels());
  if (!ok) return 1;
  std::cout << "mau_word: styles A4, Times New Roman 13, line 1.5, code Consolas 10 shaded and boxed\n";
  return 0;
}
