bash -o pipefail -c git\ ls-files\ -z\ --\ \'csrc/\*.cpp\'\ \'csrc/\*.h\'\ \'csrc/\*.cu\'\ \|\ xargs\ -0\ -r\ clang-format\ --dry-run\ --Werror
