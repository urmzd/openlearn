-- table-widths.lua: give every table column widths that keep its text inside
-- its own column.
--
-- GFM pipe tables arrive with no column widths, so pandoc's LaTeX writer emits
-- non-wrapping `l` columns and long cells run off the page. This filter shares
-- the line between the columns in proportion to their longest cells, which
-- makes the writer emit wrapping `p{width}` columns.
--
-- A share alone can be narrower than a word in the column. LaTeX does not break
-- code, nor the first word of a cell, so that text prints over the next column.
-- Each column therefore gets at least the width of its longest word. When the
-- line has no room for that, long code may break after its punctuation. When
-- that is not enough either, long plain words hyphenate.

-- Widths are in em, estimated for the build's DejaVu fonts at 10pt.
local LINE = 46.9 -- letter paper with 1in margins
local GAP = 1.2 -- \tabcolsep on both sides of a column boundary
local MONO = 0.61
local SLACK = 0.4
local HYPHENATED = 4.5 -- room that a long plain word needs when it hyphenates

local function text_width(s, bold)
  local w = 0
  for _, code in utf8.codes(s) do
    local c = code < 128 and string.char(code) or "n"
    if c:match("[iljtfrI.,:;'|!()%[%]]") then
      w = w + 0.42
    elseif c:match("[mwMW@%%]") then
      w = w + 0.98
    elseif c:match("[%uQ&]") then
      w = w + 0.76
    else
      w = w + 0.64
    end
  end
  return bold and w * 1.12 or w
end

-- A formula breaks only at a relation or an operator outside its braces.
local function math_pieces(s)
  s = s:gsub("\\[lr]eft", ""):gsub("\\text%a*", ""):gsub("\\operatorname", "")
  s = s:gsub("\\[lg]eq?%f[%A]", "="):gsub("\\approx", "="):gsub("\\to%f[%A]", "=")
  s = s:gsub("\\in%f[%A]", "="):gsub("\\cdot%f[%A]", "+"):gsub("\\times", "+")
  s = s:gsub("\\[,;:! ]", ""):gsub("\\l[no]g?%f[%A]", "xx"):gsub("\\m[ai][xn]", "xxx")
  s = s:gsub("\\%a+", "x"):gsub("\\.", "x")
  local pieces, depth, cur = {}, 0, 0
  for c in s:gmatch(utf8.charpattern) do
    if c == "{" then
      depth = depth + 1
    elseif c == "}" then
      depth = depth - 1
    elseif not c:match("[%s^_&]") then
      cur = cur + (depth > 0 and 0.5 or c:match("%u") and 0.88 or 0.62)
      if depth == 0 and c:match("[=<>+%-]") then
        pieces[#pieces + 1] = cur + 0.55
        cur = 0
      end
    end
  end
  pieces[#pieces + 1] = cur
  return pieces
end

-- Split code after punctuation and between camelCase words. A piece never
-- holds punctuation alone, so `--flag` keeps its dashes.
local function code_pieces(s)
  local pieces, cur = {}, ""
  for i = 1, #s do
    local c, following = s:sub(i, i), s:sub(i + 1, i + 1)
    cur = cur .. c
    local after_mark = c:match("[/_.:,=@|&+(%[{%-]") and following:match("[%w<{%[(*]")
    local camel = c:match("%l") and following:match("%u")
    if (after_mark or camel) and cur:match("%w") then
      pieces[#pieces + 1] = cur
      cur = ""
    end
  end
  if cur ~= "" then
    pieces[#pieces + 1] = cur
  end
  return pieces
end

local function slash_pieces(s)
  local pieces = {}
  for piece in (s:gsub("/(%w)", "/\0%1") .. "\0"):gmatch("(%Z*)%z") do
    pieces[#pieces + 1] = piece
  end
  return pieces
end

-- Measure a cell. `words` has the width of each run of text that LaTeX keeps
-- together, `piece` the widest part that remains when long code may break, and
-- `hard` the widest part when plain words may hyphenate too.
local function measure(inlines)
  local m = { words = {}, piece = 0, hard = 0, total = 0 }
  local word, piece, hard = 0, 0, 0
  local function end_piece()
    m.piece = math.max(m.piece, piece)
    m.hard = math.max(m.hard, hard)
    piece, hard = 0, 0
  end
  local function end_word()
    end_piece()
    m.words[#m.words + 1] = word
    m.total = m.total + word
    word = 0
  end
  local function add(w, hyphenated)
    word = word + w
    piece = piece + w
    hard = hard + math.min(w, hyphenated or w)
  end
  local function visit(list, bold)
    for _, el in ipairs(list) do
      if el.t == "Str" then
        for i, part in ipairs(slash_pieces(el.text)) do
          if i > 1 then
            end_piece()
          end
          add(text_width(part, bold), part:match("^%a+%p*$") and HYPHENATED)
        end
      elseif el.t == "Code" then
        for i, part in ipairs(code_pieces(el.text)) do
          if i > 1 then
            end_piece()
          end
          add(utf8.len(part) * MONO)
        end
      elseif el.t == "Math" then
        for i, w in ipairs(math_pieces(el.text)) do
          if i > 1 then
            end_word()
          end
          add(w)
        end
      elseif el.t == "Space" or el.t == "SoftBreak" or el.t == "LineBreak" then
        end_word()
        m.total = m.total + 0.32
      elseif el.content then
        visit(el.content, bold or el.t == "Strong")
      end
    end
  end
  for _, block in ipairs(inlines) do
    if block.content then
      visit(block.content, false)
    end
  end
  end_word()
  m.word = math.max(table.unpack(m.words))
  return m
end

local BREAK = pandoc.RawInline("latex", "\\allowbreak{}")

-- Let each word that is wider than its column break.
local function breakable(cell, words, width)
  local n = 1
  local function pieces_of(el, parts, make)
    local out = pandoc.Inlines({})
    for i, part in ipairs(parts) do
      if i > 1 then
        out:insert(BREAK)
      end
      out:insert(make(part))
    end
    return out
  end
  local function visit(list)
    local out = pandoc.Inlines({})
    for _, el in ipairs(list) do
      local wide = words[n] and words[n] > width
      if el.t == "Str" and wide then
        out:extend(pieces_of(el, slash_pieces(el.text), pandoc.Str))
      elseif el.t == "Code" and wide then
        out:extend(pieces_of(el, code_pieces(el.text), function(part)
          return pandoc.Code(part, el.attr)
        end))
      else
        if el.t == "Math" then
          n = n + #math_pieces(el.text) - 1
        elseif el.t == "Space" or el.t == "SoftBreak" or el.t == "LineBreak" then
          n = n + 1
        elseif el.content and el.t ~= "Note" then
          el.content = visit(el.content)
        end
        out:insert(el)
      end
    end
    return out
  end
  for _, block in ipairs(cell.contents) do
    if block.t == "Plain" or block.t == "Para" then
      block.content = visit(block.content)
      -- LaTeX hyphenates a word only after a space, so not the first one. Start
      -- the paragraph, then add an empty space where the line may not break, or
      -- a word that is too wide would move to the second line of its cell.
      local start = "\\leavevmode\\nobreak\\hspace{0pt}"
      block.content:insert(1, pandoc.RawInline("latex", start))
    end
  end
end

-- Share `line` in proportion to `wants`, but give no column less than its min.
local function share(line, wants, mins)
  local widths, fixed = {}, {}
  while true do
    local room, want = line, 0
    for i = 1, #wants do
      if fixed[i] then
        room = room - mins[i]
      else
        want = want + wants[i]
      end
    end
    local again = false
    for i = 1, #wants do
      widths[i] = fixed[i] and mins[i] or room * wants[i] / want
      if not fixed[i] and widths[i] < mins[i] then
        fixed[i], again = true, true
      end
    end
    if not again then
      return widths
    end
  end
end

local function sum(list)
  local total = 0
  for _, v in ipairs(list) do
    total = total + v
  end
  return total
end

function Table(tbl)
  local ncol = #tbl.colspecs
  if ncol == 0 then
    return nil
  end

  local wants, words, pieces, hard, cells = {}, {}, {}, {}, {}
  for i = 1, ncol do
    wants[i], words[i], pieces[i], hard[i] = 1, 1, 1, 1
  end
  local function scan(rows)
    for _, row in ipairs(rows) do
      for i, cell in ipairs(row.cells) do
        local m = measure(cell.contents)
        cells[#cells + 1] = { cell = cell, column = i, words = m.words, word = m.word }
        wants[i] = math.max(wants[i], m.total)
        words[i] = math.max(words[i], m.word + SLACK)
        pieces[i] = math.max(pieces[i], m.piece + SLACK)
        hard[i] = math.max(hard[i], m.hard + SLACK)
      end
    end
  end
  scan(tbl.head.rows)
  for _, body in ipairs(tbl.bodies) do
    scan(body.body)
  end

  local line = LINE - GAP * (ncol - 1)
  local mins = words
  if sum(mins) > line then
    mins = pieces
  end
  if sum(mins) > line then
    mins = hard
  end
  if sum(mins) > line then
    local scale = line / sum(mins)
    for i = 1, ncol do
      mins[i] = mins[i] * scale
    end
  end

  local widths = share(line, wants, mins)
  for i = 1, ncol do
    tbl.colspecs[i][2] = widths[i] / line
  end
  for _, c in ipairs(cells) do
    if c.word > widths[c.column] then
      breakable(c.cell, c.words, widths[c.column])
    end
  end
  return tbl
end
