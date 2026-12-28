# Kernel families a build may compile, each family naming those whose kernels it calls.

# Declares @p name_ a member of @p selection_ with its `SWITCH` macro, kept only with the members after `REQUIRES`.
function (stringzilla_member selection_ name_)
    cmake_parse_arguments(PARSE_ARGV 2 arg "" "SWITCH" "REQUIRES")
    set(stringzilla_${selection_}_members_
        ${stringzilla_${selection_}_members_} ${name_}
        PARENT_SCOPE
    )
    set(stringzilla_${selection_}_${name_}_switch_
        ${arg_SWITCH}
        PARENT_SCOPE
    )
    set(stringzilla_${selection_}_${name_}_requires_
        ${arg_REQUIRES}
        PARENT_SCOPE
    )
endfunction ()

# Checks the cache list `STRINGZILLA_<SELECTION>` and splits it into `stringzilla_<SELECTION>_kept_` and `_left_out_`.
function (stringzilla_members_option selection_ default_ description_)
    if (DEFINED ENV{STRINGZILLA_${selection_}})
        set(default_ "$ENV{STRINGZILLA_${selection_}}")
    endif ()
    set(STRINGZILLA_${selection_}
        "${default_}"
        CACHE STRING "${description_}"
    )
    set(members_ ${stringzilla_${selection_}_members_})
    if (STRINGZILLA_${selection_} MATCHES "^[0-9]+$")
        message(FATAL_ERROR "STRINGZILLA_${selection_} lists members, not a count; choose from: ${members_}")
    endif ()
    if (STRINGZILLA_${selection_} MATCHES ",")
        message(FATAL_ERROR "STRINGZILLA_${selection_} separates members with semicolons, not commas")
    endif ()
    set(seen_)
    foreach (name_ IN LISTS STRINGZILLA_${selection_})
        if (NOT name_ IN_LIST members_)
            message(FATAL_ERROR "STRINGZILLA_${selection_} names no member \"${name_}\"; choose from: ${members_}")
        endif ()
        if (name_ IN_LIST seen_)
            message(FATAL_ERROR "STRINGZILLA_${selection_} names \"${name_}\" twice")
        endif ()
        list(APPEND seen_ ${name_})
    endforeach ()
    foreach (name_ IN LISTS STRINGZILLA_${selection_})
        foreach (required_ IN LISTS stringzilla_${selection_}_${name_}_requires_)
            if (NOT required_ IN_LIST STRINGZILLA_${selection_})
                message(
                    FATAL_ERROR
                        "STRINGZILLA_${selection_} names \"${name_}\" without \"${required_}\", whose kernels it calls"
                )
            endif ()
        endforeach ()
    endforeach ()
    set(kept_)
    set(left_out_)
    foreach (name_ IN LISTS members_)
        if (name_ IN_LIST STRINGZILLA_${selection_})
            list(APPEND kept_ ${name_})
        else ()
            list(APPEND left_out_ ${name_})
        endif ()
    endforeach ()
    set(stringzilla_${selection_}_kept_
        ${kept_}
        PARENT_SCOPE
    )
    set(stringzilla_${selection_}_left_out_
        ${left_out_}
        PARENT_SCOPE
    )
endfunction ()

# Kernel families, the directories under `include/stringzilla/`.
stringzilla_member(FAMILIES find SWITCH STRINGZILLA_FAMILY_FIND REQUIRES compare)
stringzilla_member(FAMILIES compare SWITCH STRINGZILLA_FAMILY_COMPARE)
stringzilla_member(FAMILIES hash SWITCH STRINGZILLA_FAMILY_HASH)
stringzilla_member(FAMILIES cipher SWITCH STRINGZILLA_FAMILY_CIPHER REQUIRES hash)
stringzilla_member(FAMILIES intersect SWITCH STRINGZILLA_FAMILY_INTERSECT REQUIRES hash)
stringzilla_member(FAMILIES levenshtein SWITCH STRINGZILLA_FAMILY_LEVENSHTEIN REQUIRES utf8_runes)
stringzilla_member(FAMILIES ngrams SWITCH STRINGZILLA_FAMILY_NGRAMS)
stringzilla_member(FAMILIES regex SWITCH STRINGZILLA_FAMILY_REGEX REQUIRES find)
stringzilla_member(FAMILIES sort SWITCH STRINGZILLA_FAMILY_SORT)
stringzilla_member(
    FAMILIES
    strings
    SWITCH
    STRINGZILLA_FAMILY_STRINGS
    REQUIRES
    utf8_normalize
    find
)
stringzilla_member(FAMILIES subdocuments SWITCH STRINGZILLA_FAMILY_SUBDOCUMENTS REQUIRES regex)
stringzilla_member(FAMILIES substrings SWITCH STRINGZILLA_FAMILY_SUBSTRINGS REQUIRES find)
stringzilla_member(FAMILIES utf8_graphemes SWITCH STRINGZILLA_FAMILY_UTF8_GRAPHEMES)
stringzilla_member(FAMILIES utf8_linebreaks SWITCH STRINGZILLA_FAMILY_UTF8_LINEBREAKS)
stringzilla_member(FAMILIES utf8_normalize SWITCH STRINGZILLA_FAMILY_UTF8_NORMALIZE)
stringzilla_member(FAMILIES utf8_runes SWITCH STRINGZILLA_FAMILY_UTF8_RUNES)
stringzilla_member(FAMILIES utf8_sentences SWITCH STRINGZILLA_FAMILY_UTF8_SENTENCES)
stringzilla_member(FAMILIES utf8_tokens SWITCH STRINGZILLA_FAMILY_UTF8_TOKENS REQUIRES utf8_runes)
stringzilla_member(FAMILIES utf8_uncased SWITCH STRINGZILLA_FAMILY_UTF8_UNCASED REQUIRES find)
stringzilla_member(FAMILIES utf8_uncased_fold SWITCH STRINGZILLA_FAMILY_UTF8_UNCASED_FOLD)
stringzilla_member(FAMILIES utf8_wordbreaks SWITCH STRINGZILLA_FAMILY_UTF8_WORDBREAKS REQUIRES utf8_runes)
