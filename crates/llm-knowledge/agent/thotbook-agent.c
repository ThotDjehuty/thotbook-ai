/*
 * thotbook-agent — stable launcher for the launchd job.
 *
 * macOS keeps launchd jobs out of ~/Documents unless the launched program has
 * Full Disk Access, and that grant is tied to the program's code identity, so
 * every rebuild of thotbook-know used to need a new grant. This launcher
 * never changes: grant it once, and it runs the current
 * ~/.thotcloud/bin/thotbook-know as a child (spawn, not exec, so it stays the
 * responsible process the grant is checked against).
 */
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

extern char **environ;

int main(int argc, char **argv) {
    const char *home = getenv("HOME");
    if (!home) return 2;
    char path[4096];
    snprintf(path, sizeof path, "%s/.thotcloud/bin/thotbook-know", home);
    argv[0] = path;
    pid_t pid;
    int rc = posix_spawn(&pid, path, NULL, NULL, argv, environ);
    if (rc != 0) {
        fprintf(stderr, "thotbook-agent: cannot start %s: %s\n", path, strerror(rc));
        return 2;
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) return 2;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
