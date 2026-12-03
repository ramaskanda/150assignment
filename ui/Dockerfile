# Build the static bundle with Node, serve it with nginx (no Node at runtime).
FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
# VITE_* values are inlined at build time, so the API URL is a build arg.
ARG VITE_API_URL
ARG VITE_API_KEY
ENV VITE_API_URL=$VITE_API_URL
ENV VITE_API_KEY=$VITE_API_KEY
COPY . .
RUN npm run build

FROM nginx:1.27-alpine
ENV PORT=8080
# Only substitute PORT, so nginx's own $uri variables are left alone.
ENV NGINX_ENVSUBST_FILTER=PORT
RUN rm /etc/nginx/conf.d/default.conf
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 8080
