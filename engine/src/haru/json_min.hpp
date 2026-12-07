// src/haru/json_min.hpp - Minimal zero-dependency JSON DOM parser for config.json and safetensors headers.
#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace strata::haru::detail {

struct JsonVal {
    enum Type { Null, Bool, Number, String, Array, Object } type = Null;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    bool is_int = false;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != Object) return nullptr;
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
    int as_int(int def = 0) const {
        if (type != Number) return def;
        return is_int ? static_cast<int>(i64) : static_cast<int>(num);
    }
    int64_t as_i64(int64_t def = 0) const {
        if (type != Number) return def;
        return is_int ? i64 : static_cast<int64_t>(num);
    }
    double as_double(double def = 0.0) const { return type == Number ? num : def; }
    bool as_bool(bool def = false) const { return type == Bool ? b : def; }
    const std::string& as_str() const { return str; }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view s) : s_(s) {}

    bool parse(JsonVal& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing characters in JSON";
            return false;
        }
        return true;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n'))
            ++pos_;
    }

    bool parse_value(JsonVal& out, std::string& err) {
        skip_ws();
        if (pos_ >= s_.size()) {
            err = "unexpected end of JSON";
            return false;
        }
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, err);
        if (c == '[') return parse_array(out, err);
        if (c == '"') {
            out.type = JsonVal::String;
            return parse_string(out.str, err);
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.type = JsonVal::Bool;
            out.b = true;
            return true;
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.type = JsonVal::Bool;
            out.b = false;
            return true;
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.type = JsonVal::Null;
            return true;
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) return parse_number(out, err);
        err = std::string("unexpected JSON char: ") + c;
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            err = "expected '\"'";
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    err = "unterminated escape";
                    return false;
                }
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) {
                            err = "short unicode escape";
                            return false;
                        }
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                            else {
                                err = "bad hex in \\u escape";
                                return false;
                            }
                        }
                        if (cp < 0x80) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_number(JsonVal& out, std::string& err) {
        const size_t start = pos_;
        bool flt = false;
        if (s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            flt = true;
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            flt = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        std::string tmp(s_.substr(start, pos_ - start));
        char* endp = nullptr;
        out.type = JsonVal::Number;
        out.num = std::strtod(tmp.c_str(), &endp);
        if (!endp || *endp != '\0') {
            err = "invalid JSON number: " + tmp;
            return false;
        }
        if (!flt) {
            out.i64 = std::strtoll(tmp.c_str(), &endp, 10);
            out.is_int = (endp && *endp == '\0');
        }
        return true;
    }

    bool parse_array(JsonVal& out, std::string& err) {
        ++pos_;  // '['
        out.type = JsonVal::Array;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonVal elem;
            if (!parse_value(elem, err)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated array";
                return false;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') {
                err = "expected ',' or ']' in array";
                return false;
            }
            ++pos_;
        }
    }

    bool parse_object(JsonVal& out, std::string& err) {
        ++pos_;  // '{'
        out.type = JsonVal::Object;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                err = "expected ':' in object";
                return false;
            }
            ++pos_;
            JsonVal val;
            if (!parse_value(val, err)) return false;
            out.obj.emplace(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated object";
                return false;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') {
                err = "expected ',' or '}' in object";
                return false;
            }
            ++pos_;
        }
    }
};

}  // namespace strata::haru::detail
