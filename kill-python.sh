ps -u root -o pid=,cmd= | grep python | awk '{print $1}' | xargs -r kill
