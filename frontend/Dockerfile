FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY index.html manifest.webmanifest sw.js /usr/share/nginx/html/
COPY icons /usr/share/nginx/html/icons
COPY css /usr/share/nginx/html/css
COPY js /usr/share/nginx/html/js
# In the container the browser talks to the same origin; nginx proxies /api to the backend
COPY js/config.docker.js /usr/share/nginx/html/js/config.js
EXPOSE 80
